"""Run or verify the pinned EpistemeOS credit evidence from local files."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from uuid import uuid4
from zipfile import ZipFile


PIN = "98bfdde732a2122796313b62c6d8ecbeb532a92d"
UPSTREAM = "https://github.com/AdamCage/EpistemeOS"
PACK = "credit_scoring_v1"
STUDY = "credit-cold-start-learning"
SOURCE = Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def csv_records(path):
    data = path.read_bytes()
    binary = io.BytesIO(data)
    if path.suffix == ".gz":
        binary = gzip.GzipFile(fileobj=binary)
    records = csv.DictReader(io.TextIOWrapper(binary, encoding="utf-8-sig", newline=""))
    return records, sha(data)


def pair(args):
    scores, predictions_hash = csv_records(args.predictions)
    outcomes, outcome_hash = csv_records(args.outcomes)
    labels = {}
    for row in outcomes:
        if not row["id"] or row["id"] in labels or row["y"] not in {"0", "1"}:
            raise ValueError("outcomes need unique IDs and binary labels")
        labels[row["id"]] = int(row["y"])
    selected = {name: {} for name in (args.candidate, args.baseline)}
    if len(selected) != 2:
        raise ValueError("candidate and baseline must be different")
    for row in scores:
        if row["model"] in selected and int(row["n"]) == args.n and int(row["seed"]) == args.seed:
            model_scores = selected[row["model"]]
            if row["id"] in model_scores:
                raise ValueError(f"duplicate prediction for {row['model']}")
            model_scores[row["id"]] = float(row["p"])
    if not labels or any(set(model_scores) != labels.keys() for model_scores in selected.values()):
        raise ValueError("each model must score every outcome ID exactly once")
    return encode({
        "schema_version": 1,
        "source": {"candidate": args.candidate, "baseline": args.baseline,
                   "predictions_sha256": predictions_hash, "outcomes_sha256": outcome_hash,
                   "cohort": {"n": args.n, "seed": args.seed}},
        "rows": [[labels[key], selected[args.candidate][key], selected[args.baseline][key]]
                 for key in sorted(labels)],
    })


def install_overlay(upstream, workspace):
    """Read the committed tree and register the local pack in a temporary copy."""
    snapshot = subprocess.run(
        ["git", "-C", str(upstream), "archive", "--format=zip", PIN, "src"],
        check=True, stdout=subprocess.PIPE).stdout
    with ZipFile(io.BytesIO(snapshot)) as bundle:
        bundle.extractall(workspace)
    packages = workspace / "src" / "episteme" / "domains"
    shutil.copytree(SOURCE / PACK, packages / "packs" / PACK,
                    ignore=shutil.ignore_patterns("__pycache__"))
    for file in (packages / "packs" / PACK).rglob("*.py"):
        file.write_bytes(file.read_bytes().replace(b"\r\n", b"\n"))
    registry = packages / "registry.py"
    content = registry.read_text(encoding="utf-8")
    anchor = 'PACKS: dict[str, str] = {\n'
    if content.count(anchor) != 1:
        raise ValueError("the pinned EpistemeOS registry format changed")
    registry.write_text(content.replace(
        anchor, anchor + f'    "{PACK}": "episteme.domains.packs.{PACK}",\n', 1),
        encoding="utf-8")
    sys.path.insert(0, str(workspace / "src"))


def verified_evidence(store):
    from episteme.domain_packs import verify

    verification = verify(store)
    if (verification["status"] != "matched" or len(verification["bindings"]) != 1
            or len(verification["analyses"]) != 1):
        raise ValueError("expected one matched EpistemeOS pack binding and analysis")
    history, receipts = store.snapshot()
    events = {event["kind"]: event for event in history}
    required = {"protocol", "pack_binding", "batch_plan", "batch_settlement",
                "pack_analysis", "claim", "review_assignment"}
    if required - events.keys():
        raise ValueError(f"missing EpistemeOS events: {sorted(required - events.keys())}")
    binding = events["pack_binding"]["payload"]
    analysis = events["pack_analysis"]["payload"]
    report = json.loads(store.read(analysis["report"]))
    protocol = events["protocol"]["payload"]
    execution = events["batch_settlement"]["payload"]
    runs = {event["id"]: event for event in history if event["kind"] == "run"}
    if execution["status"] != "completed" or len(execution["slots"]) != 2:
        raise ValueError("expected two completed EpistemeOS execution slots")
    return {
        "schema_version": 1,
        "upstream": {"repository": UPSTREAM, "revision": PIN},
        "domain_pack": {"id": binding["pack_id"], "version": binding["pack_version"],
                        "code_sha256": binding["pack_code_digest"],
                        "execution_profile": binding["execution_profile"]},
        "source": report["details"]["source"], "metrics": report["details"]["metrics"],
        "paired_input_sha256": protocol["data"],
        "claim": {"statement": report["statement"], "outcome": report["outcome"],
                  "inference_mode": report["inference_mode"],
                  "scientific_validity": analysis["scientific_validity"],
                  "limitations": report["limitations"]},
        "verification": verification, "checkpoint": store.external_checkpoint(),
        "receipt_count": len(receipts),
        "execution": {
            "profile": binding["execution_profile"],
            "reanalysis_mode": analysis["replication"]["mode"],
            "runs": [{"mode": slot["mode"], "status": slot["status"], "id": slot["run"],
                      "sha256": runs[slot["run"]]["hash"],
                      "implementation_sha256": runs[slot["run"]]["payload"]["implementation"]}
                     for slot in execution["slots"]],
        },
        "events": {kind: {"id": events[kind]["id"], "sha256": events[kind]["hash"]}
                   for kind in sorted(required)},
    }


def run(args, workspace):
    from episteme.analysis_controller import advance_pack_analysis
    from episteme.batch_controller import advance_batch
    from episteme.commands import CommandService
    from episteme.domain_packs import execution_fields, store_capture
    from episteme.domains import registry
    from episteme.execution import freeze_environment
    from episteme.kernel import Actor, Kernel
    from episteme.planning import Planning
    from episteme.recovery import backup
    from episteme.search import COMPONENTS, Search
    from episteme.store import Store

    capture_dir = workspace / "capture"
    capture_dir.mkdir()
    (capture_dir / "paired.json").write_bytes(pair(args))
    planner = Actor("credit-planner", "planner")
    analyst = Actor("credit-analyst", "analyst")
    with Store(workspace / "store") as store:
        def command(action, payload):
            return CommandService(store).execute(dict(
                context=dict(command_id=uuid4().hex, expected_revision=len(store.events()),
                             actor=planner.id, role=planner.role, study_id=STUDY,
                             correlation_id=STUDY, causation_id=None),
                request=dict(version=1, action=action, payload=payload)))

        scope = {"population": "registered cohort of previously evaluated Taiwan cards",
                 "candidate": args.candidate, "baseline": args.baseline, "n": str(args.n), "seed": str(args.seed)}
        planning = Planning(store, planner)
        question = planning.question(
            study_id=STUDY, statement="What is the saved candidate minus baseline predictive loss?",
            objective="Trace and separately recalculate the paired arithmetic on saved probabilities.",
            scope=scope, constraints=["Previously opened cohort; no training, model calls or new data."],
            stopping_criteria=["One primary computation and one same-data reanalysis."])
        kernel = Kernel(store, planner)
        explanations = [
            kernel.hypothesis("Candidate reduces log loss", "Paired delta is negative",
                              "Paired delta is zero or positive", scope),
            kernel.hypothesis("Candidate does not reduce log loss", "Paired delta is zero or positive",
                              "Paired delta is negative", scope),
        ]
        explanation = planning.explanation_set(
            question=question, hypotheses=explanations, comparison_plan="Compute the fixed paired delta.")
        loaded = registry.load_pack(PACK)
        capture = store_capture(store, PACK, str(capture_dir))
        frozen = command("pack.preregister", dict(
            explanation_set=explanation, pack_id=PACK, pack_version=loaded.pack_version,
            pack_code_digest=loaded.pack_code_digest, parameters={}, host_inputs={},
            capture=capture["capture"], environment=freeze_environment(store)))
        search = Search(store, planner)
        tree = search.register_tree(
            weights={key: 1 for key in COMPONENTS}, cost_weight=0, budget=2,
            cost_unit="enqueued_attempt", max_nodes=1, max_depth=0, max_width=1,
            max_selections=1, max_retries=0)
        search.add_node(
            tree, protocol=frozen["protocol"], action="discriminate", estimated_cost=2,
            components=dict(discrimination=1, uncertainty=0, coverage=1, invalidity_risk=0),
            rationale="Use the prespecified paired comparison on the frozen rows.")
        choice = search.select_next(tree)
        binding = Kernel._get(store.events(), frozen["binding"], "pack_binding")
        batch = command("batch.plan", dict(
            selection=choice["id"], executor="credit-executor", replicator="credit-reanalyst",
            **execution_fields(store, binding)))
        settled = advance_batch(store, batch)
        if settled["status"] != "completed":
            raise RuntimeError(f"credit batch failed: {settled}")
        advance_pack_analysis(store, batch, planner=planner, analyst=analyst,
                              reviewer_actor="credit-reviewer")
        summary = verified_evidence(store)
        backup(store, workspace / "snapshot")
        receipts = store.export_receipts()

    args.output.mkdir(parents=True, exist_ok=True)
    shutil.make_archive(str(args.output / "store"), "zip", root_dir=workspace / "snapshot")
    (args.output / "receipts.jsonl").write_bytes(receipts.encode("utf-8"))
    write_summary(args.output / "evidence.json", summary)
    return summary


def write_summary(path, summary):
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def verify(args, workspace):
    from episteme.recovery import restore
    from episteme.store import Store

    expected = json.loads((args.output / "evidence.json").read_bytes())
    with ZipFile(args.output / "store.zip") as archive:
        for name in archive.namelist():
            if not (workspace / "snapshot" / name).resolve().is_relative_to(workspace / "snapshot"):
                raise ValueError("unsafe backup archive member")
        archive.extractall(workspace / "snapshot")
    restore(workspace / "snapshot", workspace / "restored")
    with Store(workspace / "restored") as store:
        observed = verified_evidence(store)
        if expected != observed:
            raise ValueError("summary differs from the verified store")
        if (args.output / "receipts.jsonl").read_bytes() != store.export_receipts().encode("utf-8"):
            raise ValueError("published receipts differ from the verified store")
    if args.predictions is not None or args.outcomes is not None:
        if args.predictions is None or args.outcomes is None:
            raise ValueError("provide both predictions and outcomes to verify the original inputs")
        if sha(pair(args)) != observed["paired_input_sha256"]:
            raise ValueError("paired-input SHA-256 differs from the regenerated source join")
    return observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "verify"])
    parser.add_argument("--episteme", type=Path, required=True, help="Local EpistemeOS Git clone.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--outcomes", type=Path)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--candidate", default="prior_linear")
    parser.add_argument("--baseline", default="logistic")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.action == "run" and (args.predictions is None or args.outcomes is None):
        parser.error("run needs --predictions and --outcomes")
    with tempfile.TemporaryDirectory(prefix="credit-episteme-") as directory:
        workspace = Path(directory)
        install_overlay(args.episteme.resolve(), workspace)
        summary = (run if args.action == "run" else verify)(args, workspace)
        print(json.dumps({"checkpoint": summary["checkpoint"], "metrics": summary["metrics"],
                          "verification": summary["verification"]["status"]}, sort_keys=True))


if __name__ == "__main__":
    main()
