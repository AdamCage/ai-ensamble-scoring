"""EpistemeOS DomainPack for reanalysis of already-open credit-score predictions."""

import hashlib
import json
import math

from episteme.domains import api

from .arithmetic import EPSILON, METRIC, SECONDARY, SECOND_PASS, encoded, metrics


PACK_ID = "credit_scoring_v1"
PACK_VERSION = "1"
PROFILE = "trusted_local_python_v1"
TOLERANCE = 1e-12
OUTPUTS = {"raw_data": "raw.json", "metrics": "metrics.json"}
RULE = "Use every registered paired row; run one primary calculation and one same-data reanalysis."
ESTIMAND = "Candidate minus baseline mean binary log loss on the same stored credit-card outcomes."
METHOD = ("Probability clipping at 1e-6; paired mean log-loss difference. "
          "Secondary ROC-AUC counts positive-negative wins with half credit for ties.")
LIMITATIONS = [
    "The underlying split and outcomes were previously opened. This is an exploratory reconstruction.",
    "Evidence refers to saved probabilities on the selected cohort. Model inference and training are not rerun.",
    "The two execution programs use the same rows; this is a same-data reanalysis, not external replication.",
    "The published contrast is a point estimate. This pack does not infer a population effect or a confidence interval.",
]
MANIFEST = {
    "contract_version": 1, "pack_id": PACK_ID, "pack_version": PACK_VERSION,
    "description": "Paired reanalysis of frozen credit-risk probabilities and observed outcomes.",
    "roster_semantics": ["deterministic_single"],
    "metrics": [
        {"name": METRIC, "unit": "nats", "description": ESTIMAND},
        {"name": SECONDARY, "unit": "proportion", "description": "Candidate minus baseline ROC-AUC."},
    ],
    "outputs": {
        "raw_data": {"path": "raw.json", "schema_id": "credit_scoring_v1/raw-v1"},
        "metrics": {"path": "metrics.json", "schema_id": "credit_scoring_v1/metrics-v1"},
    },
    "numeric_tolerance": TOLERANCE, "hidden_inputs": [],
    "execution_profiles": [PROFILE],
    "statistical_capabilities": ["estimand", "estimator", "point_estimate", "uncertainty",
                                 "confidence_interval", "effect_size", "assumptions", "sample_size",
                                 "multiple_testing", "stopping_rule", "sensitivity_analysis", "deviations"],
    "interpretation_cautions": LIMITATIONS, "capture": True,
}
PARAMETERS_SCHEMA = {"type": "object", "additionalProperties": False, "properties": {}}
EXECUTE = r"""
from pathlib import Path
import sys
if sys.argv[1:] != ["input.dat", "--seed", "0"]:
    raise ValueError("expected the deterministic roster unit 0")
raw = Path("input.dat").read_bytes()
rows = json.loads(raw)["rows"]
Path("raw.json").write_bytes(raw)
Path("metrics.json").write_bytes(encoded(metrics(rows)))
"""


def describe():
    return api.ParameterCatalog(
        schema_version=1, pack_id=PACK_ID, pack_version=PACK_VERSION,
        description=MANIFEST["description"], parameters_schema=PARAMETERS_SCHEMA, metric=METRIC,
        outputs=OUTPUTS, limitations=LIMITATIONS)


def validate_parameters(parameters):
    if api.thaw(parameters) != {}:
        raise ValueError("credit scoring pack has no free parameters")


from .capture import capture


def _checked_input(data):
    document = json.loads(data)
    rows = document["rows"]
    if (set(document) != {"schema_version", "source", "rows"} or document["schema_version"] != 1
            or set(document["source"]) != {"candidate", "baseline", "predictions_sha256", "outcomes_sha256", "cohort"}):
        raise ValueError("paired artifact has the wrong schema")
    for row in rows:
        if (not isinstance(row, list) or len(row) != 3 or type(row[0]) is not int
                or row[0] not in (0, 1) or any(type(p) not in (float, int)
                or not math.isfinite(p) or not 0 <= p <= 1 for p in row[1:])):
            raise ValueError("paired artifact carries an invalid label or probability")
    if {row[0] for row in rows} != {0, 1}:
        raise ValueError("paired ROC-AUC needs both observed classes")
    return document


def _data(request):
    if api.thaw(request.host_inputs) != {} or request.capture is None:
        raise ValueError("credit scoring needs a captured paired.json and no host inputs")
    if set(request.capture.files) != {"paired.json"}:
        raise ValueError("capture must contain only paired.json")
    data = request.capture.files["paired.json"]
    _checked_input(data)
    return data


def compile_protocol(request):
    data = _data(request)
    key = hashlib.sha256(data).hexdigest()
    return api.ProtocolDraft(
        schema_version=1, design=MANIFEST["description"] + " Previously opened outcomes.",
        analysis_plan=METHOD, metric=METRIC, stopping_rule=RULE, roster=[0],
        roster_semantics="deterministic_single", sample_size_scope="total", run_limit=2,
        replication_tolerance=TOLERANCE, seen_data=[key],
        statistical_design={
            "schema_version": 1, "mode": "exploratory", "experimental_unit": "credit card",
            "estimand": ESTIMAND, "primary_metric": {"name": METRIC, "unit": "nats"},
            "secondary_metrics": [{"name": SECONDARY, "unit": "proportion"}],
            "sample_size": len(_checked_input(data)["rows"]),
            "sample_size_rationale": "All saved aligned observations in the declared comparison.",
            "uncertainty": {"method": "not_applicable", "resampling_unit": None,
                            "rationale": "This pack records only the fixed-cohort point estimates."},
            "exclusions": [], "stopping_rule": {"kind": "fixed_sample", "rule": RULE},
            "multiple_testing": {"family": [METRIC], "correction": "none",
                                 "rationale": "One primary contrast; secondary AUC is descriptive."},
            "data_splits": [{"id": "opened_credit_cohort", "digest": key,
                             "role": "discovery", "exposure_policy": "open"}],
        })


def compile_execution(request):
    from .arithmetic import PRIMARY_SOURCE

    return api.ExecutionPlan(
        primary_program=(PRIMARY_SOURCE + EXECUTE).encode(),
        reanalysis_program=(SECOND_PASS + EXECUTE).encode(),
        input=_data(request), outputs=OUTPUTS, wall_seconds=45, max_output_bytes=8 * 1024 * 1024,
        required_capabilities=[], execution_profile=PROFILE,
        environment_requirements=api.environment_requirements())


def validate_protocol(context):
    protocol = context.protocol
    split = protocol["statistical_design"]["data_splits"][0]
    if (protocol["protocol_mode"] != "exploratory" or protocol["metric"] != METRIC
            or protocol["data"] != context.execution_plan["input"]["sha256"]
            or protocol["data"] != split["digest"] or split["role"] != "discovery"
            or protocol["data"] not in protocol["seen_data"]):
        raise ValueError("protocol must pin the previously-opened data as discovery evidence")


def _expected(context, cas, slot):
    key = context.protocol["data"]
    if key != slot["outputs"]["raw_data"]:
        raise ValueError("execution did not preserve the frozen row bytes")
    document = _checked_input(cas.read(key))
    expected = metrics(document["rows"])
    observed = cas.json(slot["outputs"]["metrics"], "credit metrics")
    if set(observed) != set(expected) or any(
            type(observed[name]) not in (int, float)
            or abs(observed[name] - value) > TOLERANCE for name, value in expected.items()):
        raise ValueError("recorded metrics disagree with the frozen rows")
    return document, expected, observed


def validate_outputs(context, cas):
    result = []
    for slot in context.slots:
        findings = []
        try:
            _expected(context, cas, slot)
        except (ValueError, KeyError, TypeError) as exc:
            findings.append(str(exc))
        result.append(api.OutputCheck(
            schema_version=1, slot=slot["slot"], roster_unit=slot["roster_unit"], mode=slot["mode"],
            result=slot["result"], raw_data=slot["outputs"]["raw_data"],
            metrics=slot["outputs"]["metrics"], status="failed" if findings else "passed",
            findings=findings))
    return result


def recompute_metrics(context, cas):
    _, expected, primary = _expected(context, cas, context.slot("primary:0"))
    _, _, second = _expected(context, cas, context.slot("reanalysis:0"))
    value = expected[METRIC]
    return [api.Recomputation(
        schema_version=1, roster_unit=0, metric=METRIC, recomputed=value,
        primary_recorded=primary[METRIC], reanalysis_recorded=second[METRIC],
        primary_absolute_difference=abs(value - primary[METRIC]),
        reanalysis_absolute_difference=abs(value - second[METRIC]), tolerance=TOLERANCE)]


def analyse(context, cas, checks, recomputations):
    if any(check.status != "passed" for check in checks) or len(recomputations) != 1:
        raise ValueError("paired evidence is incomplete")
    document, score, _ = _expected(context, cas, context.slot("primary:0"))
    point = recomputations[0].recomputed
    design = context.draft.typed_design()
    source = document["source"]
    report = api.StatisticalReport.from_dict({
        "schema_version": 1, "protocol_hash": context.protocol_hash,
        "estimand": api.supplied({"protocol_hash": context.protocol_hash, "text": design.estimand}),
        "estimator": api.supplied({"name": "paired_log_loss", "hook": "recompute_metrics",
                                   "description": METHOD}),
        "point_estimate": api.supplied({
            "metric": METRIC, "unit": design.primary_metric.unit, "value": point,
            "by_roster_unit": [{"roster_unit": 0, "value": point}]}),
        "uncertainty": api.not_applicable("The protocol records fixed-cohort point estimates."),
        "confidence_interval": api.not_applicable("No confidence interval is part of this pack."),
        "effect_size": api.supplied({"measure": "paired log-loss difference", "value": point,
                                     "reference": source["baseline"]}),
        "assumptions": api.supplied([{
            "assumption": "Scores are aligned to the same outcome rows.",
            "status": "holds", "reference": "Both columns are aligned by a checked unique-ID join prior to capture.",
        }]),
        "sample_size": api.supplied({
            "experimental_unit": design.experimental_unit, "unit_scope": "total",
            "planned": design.sample_size, "planned_total": design.sample_size,
            "analysed": score["rows"], "exclusions": [], "missing_slots": []}),
        "multiple_testing": api.supplied({
            "family": [METRIC], "claim_position": "1", "correction": "none", "adjusted_result": None}),
        "stopping_rule": api.supplied({
            "rule_sha256": hashlib.sha256(RULE.encode()).hexdigest(), "roster_complete": True,
            "interim_looks": 0}),
        "sensitivity_analysis": api.supplied([]), "deviations": api.supplied([]),
    })
    return api.AnalysisReport(
        pack_id=PACK_ID, pack_version=PACK_VERSION, protocol_hash=context.protocol_hash,
        statement=(f"On the previously opened cohort of {score['rows']} cards, {source['candidate']} "
                   f"minus {source['baseline']} has paired log loss difference {point:.10g} nats "
                   f"and ROC-AUC difference {score[SECONDARY]:.10g}."),
        limitations=LIMITATIONS, outcome="inconclusive", inference_mode="exploratory",
        details={"metrics": score, "source": source, "clipping_epsilon": EPSILON},
        statistical_report=report)
