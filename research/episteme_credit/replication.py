"""Native EpistemeOS registration and evidence linkage for the blind SBA replication."""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from uuid import uuid4
from zipfile import ZipFile

from research.episteme_credit.run import PIN, UPSTREAM, install_overlay, sha, encode, write_summary
from research.episteme_credit import replication_replay

PUBLIC = Path("public/cold-start/replication")
GOV = PUBLIC / "governance"
TRAIN = Path("data/cold-start/sba_train.csv")
TEST = Path("data/cold-start/replication_test_x.csv")
PROGRAM = Path("research/cold_start/replication.py")
DESIGN = PUBLIC / "design.json"
PROTOCOL = PUBLIC / "protocol.md"
FREEZE = PUBLIC / "freeze.json"
PREDICTIONS = PUBLIC / "predictions.csv.gz"
CONTRAST = "source_restricted_tabicl_minus_lightgbm"
METRIC = "delta_auc"
SEED = 8120
MARGIN = 0.02
STUDY = "sba-out-of-time-2020-22"
SCOPE = {"population": "originated and eligible SBA 7(a) retail loans, 2020–2022",
         "training": "five fixed 1000-label manufacturing contexts from 2010–2013",
         "endpoint": "36-month recorded charge-off"}
LITERATURE = (
    {
        "title": "TabICLv2: A better, faster, scalable, and open tabular foundation model",
        "year": 2026,
        "authors": ["Jingang Qu", "David Holzmüller", "Gaël Varoquaux", "Marine Le Morvan"],
        "locators": [("doi", "10.48550/arXiv.2602.11139"),
                     ("url", "https://arxiv.org/abs/2602.11139v2"),
                     ("url", "https://proceedings.mlr.press/v306/qu26a.html")],
        "statement": "The authors introduce a tabular foundation model for classification and regression with synthetic pretraining.",
    },
    {
        "title": "Credit Risk Modeling Using Transfer Learning and Domain Adaptation",
        "year": 2022,
        "authors": ["Hendra Suryanto", "Ashesh Mahidadia", "Michael Bain", "Charles Guan", "Ada Guan"],
        "locators": [("doi", "10.3389/frai.2022.868232"),
                     ("url", "https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2022.868232/full")],
        "statement": "The authors study transferring credit PD models across lending domains when target labels are limited.",
    },
)


def hashes(paths):
    return {path.as_posix(): sha(path.read_bytes()) for path in paths}


def unique_event(store, kind):
    matches = [event for event in store.events() if event["kind"] == kind]
    if len(matches) != 1:
        raise ValueError(f"Expected one {kind} event, found {len(matches)}")
    return matches[0]


def command(store, actor, action, **payload):
    from episteme.commands import CommandService

    return CommandService(store).execute({
        "context": {"command_id": uuid4().hex, "expected_revision": len(store.events()),
                    "actor": actor.id, "role": actor.role, "study_id": STUDY,
                    "correlation_id": STUDY, "causation_id": None},
        "request": {"version": 1, "action": action, "payload": payload},
    })


def record_literature(store, planner):
    for record in LITERATURE:
        source = command(store, planner, "literature.record_source", **{
            name: record[name] for name in ("title", "year", "authors")
        })
        for kind, value in record["locators"]:
            locator = command(store, planner, "literature.record_locator",
                              source=source, locator_kind=kind, locator=value)
            command(store, planner, "literature.record_claim",
                    locator=locator, statement=record["statement"])


def preregister(store, planner):
    from episteme.kernel import Kernel
    from episteme.planning import Planning

    if PREDICTIONS.exists() or (PUBLIC / "outcomes.csv").exists():
        raise ValueError("Registration must precede predictions and outcome release")
    with TEST.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if "id" not in rows.fieldnames or {"y", "LoanStatus", "ChargeOffDate"} & set(rows.fieldnames):
            raise ValueError("Expected blind test design with ID and no outcomes")
        ids = [row["id"] for row in rows]
    if not all(ids) or len(ids) != len(set(ids)) or len(ids) != 7000:
        raise ValueError("Expected 7,000 distinct test IDs")
    manifest = {
        "sha256": hashes([TRAIN, TEST, DESIGN, PROTOCOL, PROGRAM]),
        "test_ids_sha256": sha(encode(sorted(ids))),
        "test_n": len(ids),
        "id_digest_encoding": "sorted unique IDs as canonical JSON UTF-8",
    }
    protocol_sha = store.put(PROTOCOL.read_bytes())
    record_literature(store, planner)
    planning = Planning(store, planner)
    kernel = Kernel(store, planner)
    question = planning.question(
        study_id=STUDY, scope=SCOPE,
        statement="Does TabICLv2 preserve a practical advantage over LightGBM under manufacturing-to-retail transfer on new SBA vintages?",
        objective="Discriminate sector-transfer gains from sensitivity to contract terms and context composition.",
        constraints=["No local labels for the primary comparison.", "No external model calls.",
                     "Public outcomes are withheld procedurally by the release phase."],
        stopping_criteria=["One fixed 7,000-ID attempt and one prespecified paired analysis."],
    )
    hypotheses = [
        kernel.hypothesis(
            "Transferable nonlinear structure supports an advantage on restricted facts.",
            "The lower paired ROC-AUC interval endpoint exceeds +0.02.",
            "The upper paired interval endpoint falls below +0.02.", SCOPE),
        kernel.hypothesis(
            "The earlier large gap depends on contract fields or the original context.",
            "The restricted-input advantage is below +0.02 or lacks precision; secondary comparisons quantify sensitivity.",
            "The lower paired interval endpoint exceeds +0.02 even on restricted inputs.", SCOPE),
    ]
    explanations = planning.explanation_set(
        question=question, hypotheses=hypotheses,
        comparison_plan="Primary restricted source-only TabICLv2 minus LightGBM, averaged over the five fixed contexts. Secondary contract and local-history comparisons.",
    )
    protocol = kernel.preregister_for_set(
        explanation_set=explanations, design=f"Written protocol SHA-256 {protocol_sha}.",
        metric=METRIC, analysis_plan="Paired borrower bootstrap, 2,000 draws, conditional on the five fixed contexts; benchmark +0.02 ROC-AUC.",
        stopping_rule="Fixed 7,000 selected IDs; apply the written shared outcome validity rule.",
        seeds=[SEED], run_limit=2, implementation=store.put(PROGRAM.read_bytes()),
        environment=store.put_json({"python": sys.version, "freeze": "training and model configuration in replication program"}),
        data=store.put_json(manifest), replication_tolerance=1e-10,
    )
    return {"protocol_id": protocol, **manifest}


def check_bound_files(store, protocol):
    manifest = json.loads(store.read(protocol["payload"]["data"]))
    if hashes([Path(name) for name in manifest["sha256"]]) != manifest["sha256"]:
        raise ValueError("Frozen preregistration inputs changed")
    return manifest


def seal(store, planner):
    from episteme.kernel import Kernel

    if (PUBLIC / "outcomes.csv").exists():
        raise ValueError("Prediction registration must precede outcome release")
    protocol = unique_event(store, "protocol")
    check_bound_files(store, protocol)
    evidence = {"sha256": hashes([FREEZE, PREDICTIONS]), "uses_test_outcomes": False}
    event = Kernel(store, planner).expose_data(data=store.put_json(evidence),
        purpose="Register the hash of predictions and the freeze record before outcome release.",
        protocol=protocol["id"])
    return {"protocol_id": protocol["id"], "prediction_event": event, **evidence}


def find_primary(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        selected = [row for row in csv.DictReader(stream) if row["contrast"] == CONTRAST]
    if len(selected) != 1:
        raise ValueError("Expected one prespecified primary contrast")
    row = selected[0]
    result = {key: float(row[key]) for key in (METRIC, "lo", "hi")}
    result.update({key: int(row[key]) for key in ("n", "events")})
    if not all(math.isfinite(value) for value in result.values()) or not result["lo"] <= result[METRIC] <= result["hi"]:
        raise ValueError("Invalid primary paired result")
    if not 0 < result["events"] < result["n"] <= 7000:
        raise ValueError("Invalid paired test coverage")
    return result


def link(store, review):
    from episteme.kernel import Actor, Kernel

    protocol = unique_event(store, "protocol")
    pre = check_bound_files(store, protocol)
    sealed = json.loads(store.read(unique_event(store, "data_exposure")["payload"]["data"]))
    if hashes([FREEZE, PREDICTIONS]) != sealed["sha256"]:
        raise ValueError("Predictions changed after the blind freeze")
    primary = find_primary(PUBLIC / "paired.csv")
    if not review:
        raise ValueError("Provide the actual reviewer notes to preserve the review record")
    release = PUBLIC / "release.json"
    released_exclusions = json.loads(release.read_bytes())["excluded_invalid_dates"]
    replay = replication_replay.replay(PREDICTIONS, PUBLIC / "outcomes.csv", released_exclusions)
    if abs(primary[METRIC] - replay[METRIC]) > protocol["payload"]["replication_tolerance"] or any(
        primary[key] != replay[key] for key in ("n", "events")
    ):
        raise ValueError("Independent same-data point estimate or cohort differs")
    result_paths = [release, *[PUBLIC / name for name in ("outcomes.csv", "metrics.csv", "paired.csv")]]
    raw = {"sha256": hashes(result_paths) | sealed["sha256"],
           "design_sha256": pre["sha256"][DESIGN.as_posix()],
           "test_ids_sha256": pre["test_ids_sha256"]}
    notes = {path.as_posix(): store.put(path.read_bytes()) for path in review}
    execution = Kernel(store, Actor("sba-replication-recorder", "executor"))
    raw_artifact = store.put_json(raw)
    run = execution.start_run(protocol["id"], seed=SEED,
        implementation=protocol["payload"]["implementation"],
        environment=protocol["payload"]["environment"],
        command=["python", "-m", "research.cold_start.replication", "evaluate"])
    result = execution.finish_run(run, status="completed",
        outputs={"raw_data": raw_artifact, "metrics": store.put_json(primary),
                 "log": store.put_json({"mode": "external_execution_artifact_import",
                                        "review_documents": notes, "scientific_validity": "not_assessed"}),
                 "paired_table": store.put((PUBLIC / "paired.csv").read_bytes()),
                 **{f"review_document_{i}": digest for i, digest in enumerate(notes.values(), start=1)}})
    replicator = Kernel(store, Actor("sba-point-reanalysis", "replicator"))
    replica = replicator.start_run(protocol["id"], seed=SEED, replicate_of=run,
        implementation=store.put(Path(replication_replay.__file__).read_bytes()),
        environment=store.put_json({"python": sys.version, "dependencies": "standard library"}),
        command=["python", "-m", "research.episteme_credit.replication", "link"])
    replica_result = replicator.finish_run(replica, status="completed", outputs={
        "raw_data": raw_artifact, "metrics": store.put_json(replay),
        "log": store.put_json({"mode": "same-data reanalysis", "scope": "paired AUC point estimate"}),
    })
    analyst = Kernel(store, Actor("sba-replication-analyst", "analyst"))
    verdict = "supports" if primary["lo"] > MARGIN else "refutes" if primary["hi"] < MARGIN else "inconclusive"
    claim = analyst.claim(
        protocol=protocol["id"], scope=SCOPE, evidence=[run, replica], outcome=verdict,
        statement=(f"The paired ROC-AUC difference was {primary[METRIC]:+.5f}, 95% interval "
                   f"[{primary['lo']:+.5f}, {primary['hi']:+.5f}], against a +0.02 practical gain."),
        limitations=["This concerns originated SBA 7(a) loans in one transfer direction.",
                     "Uncertainty is conditional on the five fixed histories.",
                     "Execution and review are external to this store; the artifacts are linked by digest."],
        inference_mode="descriptive",
    )
    return {"protocol_id": protocol["id"], "run_id": run, "result_id": result, "claim_id": claim,
            "reanalysis_run_id": replica, "reanalysis_result_id": replica_result, "reanalysis": replay,
            "primary": primary, "review_documents": notes, "sha256": raw["sha256"],
            "scientific_validity": "not_assessed", "mechanical_gate": analyst.gate(claim)}


def restore_archive(archive_path, workspace, store_path):
    from episteme.recovery import restore

    dest = workspace / "backup"
    with ZipFile(archive_path) as archive:
        for name in archive.namelist():
            if not (dest / name).resolve().is_relative_to(dest):
                raise ValueError("Unsafe snapshot archive path")
        archive.extractall(dest)
    restore(dest, store_path)


def publish(store, workspace, output, phase, summary):
    from episteme.recovery import backup

    snapshot = workspace / "snapshot"
    base = output / phase
    backup(store, snapshot)
    shutil.make_archive(str(base), "zip", root_dir=snapshot)
    base.with_suffix(".events.jsonl").write_bytes(b"\n".join(encode(event) for event in store.events()) + b"\n")
    base.with_suffix(".receipts.jsonl").write_bytes(store.export_receipts().encode())
    write_summary(base.with_suffix(".json"), summary | {
        "checkpoint": store.external_checkpoint(), "upstream": {"repository": UPSTREAM, "revision": PIN},
    })


def verify(store, output, phase):
    from episteme.kernel import Actor, Kernel

    path = output / f"{phase}.json"
    summary = json.loads(path.read_bytes())
    base = path.with_suffix("")
    events = b"\n".join(encode(event) for event in store.events()) + b"\n"
    for suffix, expected in (
        (".events.jsonl", events),
        (".receipts.jsonl", store.export_receipts().encode()),
    ):
        if base.with_suffix(suffix).read_bytes() != expected:
            raise ValueError(f"Snapshot {suffix} mismatch")
    if summary["checkpoint"] != store.external_checkpoint():
        raise ValueError("Snapshot checkpoint mismatch")
    manifest = json.loads(store.read(unique_event(store, "protocol")["payload"]["data"]))
    if phase == "preregistration" and any(summary[key] != value for key, value in manifest.items()):
        raise ValueError("Preregistration summary differs from the native protocol")
    if phase == "prediction_registration":
        if not events.startswith((output / "preregistration.events.jsonl").read_bytes()):
            raise ValueError("Prediction registration does not extend preregistration history")
        sealed = json.loads(store.read(unique_event(store, "data_exposure")["payload"]["data"]))
        if summary["sha256"] != sealed["sha256"]:
            raise ValueError("Prediction summary differs from the native exposure")
    if phase == "evidence":
        if not events.startswith((output / "prediction_registration.events.jsonl").read_bytes()):
            raise ValueError("Evidence does not extend prediction registration history")
        results = {event["id"]: event["payload"]["outputs"]
                   for event in store.events() if event["kind"] == "result"}
        record = results[summary["result_id"]]
        if json.loads(store.read(results[summary["reanalysis_result_id"]]["metrics"])) != summary["reanalysis"]:
            raise ValueError("Reanalysis summary differs from the native metric artifact")
        if json.loads(store.read(record["metrics"])) != summary["primary"]:
            raise ValueError("Result summary differs from the native metric artifact")
        if json.loads(store.read(record["raw_data"]))["sha256"] != summary["sha256"]:
            raise ValueError("Result hashes differ from the native data artifact")
        if json.loads(store.read(record["log"]))["review_documents"] != summary["review_documents"]:
            raise ValueError("Review history differs from the native log")
        observed_gate = Kernel(store, Actor("sba-verifier", "analyst")).gate(summary["claim_id"])
        if observed_gate != summary["mechanical_gate"]:
            raise ValueError("Restored claim gate differs from the published mechanical result")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["preregister", "seal", "link", "verify"])
    parser.add_argument("--episteme", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=GOV)
    parser.add_argument("--review", type=Path, action="append")
    parser.add_argument("--phase", default="evidence", choices=["preregistration", "prediction_registration", "evidence"])
    args = parser.parse_args()
    phase = {"preregister": "preregistration", "seal": "prediction_registration",
             "link": "evidence", "verify": args.phase}[args.action]
    args.output.mkdir(parents=True, exist_ok=True)
    if args.action != "verify" and (args.output / f"{phase}.zip").exists():
        raise FileExistsError(f"Refusing to replace the existing {phase} snapshot")
    with tempfile.TemporaryDirectory(prefix="sba-replication-") as candidate:
        workspace = Path(candidate)
        install_overlay(args.episteme.resolve(), workspace)
        from episteme.kernel import Actor
        from episteme.store import Store

        store_path = workspace / "store"
        prior = {"seal": "preregistration", "link": "prediction_registration", "verify": phase}.get(args.action)
        if prior is not None:
            restore_archive(args.output / f"{prior}.zip", workspace, store_path)
        planner = Actor("sba-replication-planner", "planner")
        with Store(store_path) as store:
            if args.action == "verify":
                print(json.dumps(verify(store, args.output, phase), indent=2))
                return
            if prior:
                verify(store, args.output, prior)
            if args.action == "preregister":
                summary = preregister(store, planner)
            elif args.action == "seal":
                summary = seal(store, planner)
            else:
                summary = link(store, args.review)
            publish(store, workspace, args.output, phase, summary)
            print(json.dumps({"phase": phase, "checkpoint": store.external_checkpoint()}, indent=2))


if __name__ == "__main__":
    main()
