"""Verify blind inputs, snapshot predictions, and release only the two registered sets of outcomes."""
import argparse
import json
import platform
import sqlite3
import zipfile
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from importlib.metadata import distributions

import numpy as np
import pandas as pd

from research.evaluate import indexed_csv, llm_scores, require_ids
from research.llm import EXTERNAL_VARIANTS, canonical, read_events
from . import llm, remote
from .llm_ollama import LEDGER
from .llm_replay import replay
from .ml_segment import build_segment_hybrid
from .prepare import DATA, OUT, ROOT, SCHEMA, SOURCE, digest, key, sheet
from .response_audit import build as score_only

SEALED = DATA / "sealed"
MANIFEST = OUT / "freeze.json"
PREDICTIONS = {
    "holdout": OUT / "llm/holdout_predictions.jsonl",
    "external": OUT / "routerai/external_predictions.jsonl",
}


def now():
    return datetime.now(timezone.utc).isoformat()


def write_once(path, content):
    """A replay may confirm an existing file but never replace a different frozen result."""
    data = content.encode() if isinstance(content, str) else content
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"{path.name} differs from its existing snapshot")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as file:
        file.write(data)


def journal_audit(events):
    reserved, terminal, attempts, runners = {}, set(), Counter(), {}
    cost = Decimal(0)
    unknown_reserve=Decimal(0)
    unknown=0
    receipts = json.loads((remote.REMOTE/"billing_reconciliation.json").read_text())
    for event in events:
        ident = event["observation_id"]
        extra=event["variant"]=="deepseek-flash-latest/json"
        if extra and (event["attempt_number"]!=5 or not event["external"]):
            raise ValueError("DeepSeek must be the fifth attempt")
        if not extra and runners.setdefault(ident, event["external"]) != event["external"]:
            raise ValueError("ID reused across local and external experiments")
        if event["status"] in {"input_missing", "budget_exhausted"} and not event["counted"]:
            continue
        token = (ident, event["attempt_number"])
        if event["counted"]:
            attempts[ident] += 1
            if token in reserved or attempts[ident] > 5 or attempts[ident] != event["attempt_number"]:
                raise ValueError("Duplicate, discontinuous or excessive attempt")
            reserved[token] = (event["variant"], event["input_hash"], event.get("reserved_micro_rub",0))
        else:
            if token in terminal or token not in reserved or reserved[token][:2] != (event["variant"], event["input_hash"]):
                raise ValueError("Orphan, altered or duplicate terminal event")
            terminal.add(token)
            if event["external"]:
                if event.get("cost_rub") is None:
                    if not extra or event.get("billing_verified") or event["status"]=="scored" or reserved[token][2]<=0:
                        raise ValueError("An unpriced response must be a failed supplementary attempt with a cash reserve")
                    unknown+=1
                    unknown_reserve+=Decimal(reserved[token][2])/1_000_000
                    continue
                value = Decimal(str(event["cost_rub"]))
                if not event.get("billing_verified"):
                    rec = receipts.get(event.get("request_id"), {})
                    if rec.get("model") != event["model"] or Decimal(rec["total_cost_rub"]) != value:
                        raise ValueError("Unreconciled charge")
                cost += value
    pooled_cost=cost
    upper=cost+unknown_reserve
    budget=OUT/"deepseek/budget_summary.json"
    if budget.exists():
        account=json.loads(budget.read_text(encoding="utf-8"))
        if "conservative_total_upper_rub" in account:
            global_study=account["global_system_only"]
            if (global_study["attempts"]!=5 or global_study["settled"]!=5 or global_study["per_applicant_calls"]!=0
                    or global_study["external_attempts"]!=3):
                raise ValueError("Incomplete observation-free global control")
            pooled_cost += Decimal(global_study["verified_billed_rub"])
            upper += Decimal(str(global_study["upper_rub"]))
            formats=account["global_answer_formats"]
            if (formats["attempts"]!=4 or formats["settled"]!=4 or formats["external_attempts"]!=4
                    or formats["per_applicant_calls"]!=0):
                raise ValueError("Incomplete direct four-format experiment")
            pooled_cost += Decimal(formats["verified_billed_rub"])
            upper += Decimal(str(formats["upper_rub"]))
            if (Decimal(account["verified_external_charges_rub"]) != pooled_cost or
                    account["unpriced_settled_external_attempts"] != unknown+global_study["unpriced_settled_external_attempts"]+formats["unpriced_settled_external_attempts"]
                    or account["per_applicant_attempts"] != len(terminal)):
                raise ValueError("Independently recomputed cost ledger differs from provider budget summary")
            tightened=Decimal(str(account["conservative_total_upper_rub"]))
            if tightened<pooled_cost:
                raise ValueError("Cash bound must cover every known receipt")
            upper=min(upper,tightened)
    if set(reserved) != terminal or upper > Decimal(1500):
        raise ValueError("Unresolved calls or project budget exceeded")
    return {"attempts": len(terminal), "observations": len(attempts), "max_attempts": max(attempts.values()),
            "attempts_histogram": dict(Counter(attempts.values())), "verified_per_record_rub": str(cost),
            "project_verified_remote_rub":str(pooled_cost),
            "unpriced_terminals":unknown,"unpriced_full_reserve_rub":str(unknown_reserve),"project_upper_rub":str(upper)}


def freeze():
    if MANIFEST.exists():
        return verify()
    if any((SEALED/f"{k}_y.csv").exists() for k in PREDICTIONS):
        raise ValueError("Cannot create a new freeze after outcome release")
    if LEDGER.with_suffix(".lock").exists() or (remote.REMOTE/"run.lock").exists() or (OUT/"deepseek/run.lock").exists():
        raise ValueError("Wait for scoring to finish before snapshot")
    source_manifest = json.loads((OUT/"input_manifest.json").read_text())
    for name, value in source_manifest["files"].items():
        if digest(DATA/name) != value:
            raise ValueError(f"Changed cohort: {name}")
    if digest(SOURCE) != source_manifest["source_sha256"]:
        raise ValueError("Source archive has changed")
    split = indexed_csv(DATA/"splits.csv")
    if (split.groupby("group").split.nunique().max() != 1
            or split.query("split=='dev'").groupby("group").fold.nunique().max() != 1):
        raise ValueError("A group spans multiple splits")
    events = list(read_events(LEDGER))
    with sqlite3.connect(LEDGER.resolve().as_uri()+"?mode=ro",uri=True) as db:
        extra_events = [json.loads(row[0]) for row in db.execute("SELECT payload FROM deepseek_events ORDER BY seq")]
    combined = [*events,*extra_events]
    from .deepseek import budget_summary
    from .system_only import validated_rows, freeze_paths
    from . import format_hypotheses
    validated_rows(require_complete=True)
    if format_hypotheses.report()["global_calls"]!=4:
        raise ValueError("Missing new-market answer format")
    budget_summary()
    audit = journal_audit(combined)
    completed = {e["observation_id"] for e in extra_events if not e["counted"]}
    required = set(split.index[split.split.isin(PREDICTIONS)])
    if not required.issubset(completed):
        raise ValueError("Missing DeepSeek terminal events in an evaluation cohort")
    # Resolve every component and fallback from the original financial facts, model contract and ledger.
    for cohort, path in PREDICTIONS.items():
        external = cohort == "external"
        variants = EXTERNAL_VARIANTS if external else llm.VARIANTS
        runner = "routerai" if external else "local"
        rows = replay(llm.observations(DATA/f"{cohort}_x.csv"), events, variants=variants,
                      render_input=remote.build if external else llm.render, runner=runner)
        records = list(rows)
        if any(r["attempts"] != 4 or {"reserved","unattempted"}.intersection(r["statuses"].values())
               for r in records):
            raise ValueError(f"{cohort} does not have four final component records per ID")
        # Local replay CLI uses native platform line endings. Compare its parsed records as well.
        if path.exists():
            saved = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            if saved != records:
                raise ValueError(f"Saved component predictions differ for {cohort}")
        else:
            write_once(path, "".join(canonical(row)+"\n" for row in records))
        if external:
            score_only(events, {r["id"]:r for r in records}).to_csv(remote.REMOTE/"score_only_sensitivity.csv")
        ml = indexed_csv(OUT/f"ml/scores_{cohort}.csv")
        ensemble = llm_scores(path, runner)
        expected = split.loc[split.split.eq(cohort)].index
        require_ids(ml, expected, "ML")
        require_ids(ensemble, expected, "LLM")
        if (not np.isfinite(ml.to_numpy()).all()
                or not np.allclose(ml.expert_rule, ensemble.llm_expert, atol=1e-12, rtol=0)):
            raise ValueError("ML predictions or expert fallback mismatch")
    SEALED.mkdir(parents=True, exist_ok=True)
    write_once(SEALED/"attempts.jsonl", "".join(canonical(row)+"\n" for row in combined))
    packages = sorted((d.metadata["Name"], d.version) for d in distributions() if d.metadata["Name"])
    write_once(SEALED/"packages.txt", "Python "+platform.python_version()+"\n"+"\n".join(f"{n}=={v}" for n,v in packages)+"\n")
    build_segment_hybrid(OUT/"ml/scores_segment.csv", PREDICTIONS["holdout"], OUT/"ml/scores_segment_hybrid.csv")
    from .deepseek_evaluation import build_blind_supplement
    from .deepseek import predictions as deepseek_predictions
    from .prompt_audit import build as audit_inputs
    checked=audit_inputs()
    if not checked.verified_requests.eq(checked.declared_n).all() or checked.verified_requests.sum()!=7500:
        raise ValueError("Incomplete audit of primary and DeepSeek input hashes")
    for cohort in PREDICTIONS:
        received=indexed_csv(OUT/f"deepseek/{cohort}_scores.csv")
        rebuilt=deepseek_predictions(cohort).set_index("id").sort_index()
        require_ids(rebuilt, received.index, "DeepSeek replay")
        if (not rebuilt.status.equals(received.status) or
                not np.allclose(rebuilt[["score_valid","score_fallback"]],received[["score_valid","score_fallback"]],
                                atol=1e-12,rtol=0,equal_nan=True)):
            raise ValueError("DeepSeek scores differ from reconstructed input and response")
        build_blind_supplement(cohort)
    sources = [*sorted((ROOT/"research/taiwan").glob("*.py")), ROOT/"research/evaluate.py",
               ROOT/"research/feature_eda.py", ROOT/"research/features.py",
               ROOT/"research/llm.py", ROOT/"research/llm_ollama.py", ROOT/"research/llm_routerai.py"]
    with zipfile.ZipFile(SEALED/"code.zip","w",zipfile.ZIP_DEFLATED) as archive:
        for path in sources:
            archive.write(path,path.relative_to(ROOT).as_posix())
    files = [SOURCE, *[DATA/n for n in source_manifest["files"]], *SCHEMA.glob("*.*"),
             DATA/"feature_matrix.parquet", DATA/"median_ratios.parquet", DATA/"external_smoke_x.csv",DATA/"smoke_v3_x.csv",
             OUT/"llm/prompt_templates.json", OUT/"routerai/prompt_templates.json", *sorted((OUT/"llm").glob("smoke_*")),
             OUT/"llm/holdout_diagnostics.json", OUT/"llm/sensitivity.json", OUT/"llm/sensitivity.csv",
             OUT/"design.md", OUT/"input_manifest.json", OUT/"features/dictionary.md",
             OUT/"ml/protocol.md", OUT/"llm/protocol.md", OUT/"llm/catalog.json",
             OUT/"ml/scores_segment.csv", OUT/"ml/scores_segment_hybrid.csv", OUT/"ml/scores_segment_matched.csv",
             OUT/"ml/segment_matched_metadata.json", OUT/"ml/scores_holdout.csv", OUT/"ml/scores_external.csv",
             OUT/"ml/scores_median_ratios_holdout.csv", OUT/"ml/scores_median_ratios_external.csv",
             OUT/"ml/scores_median_ratios_oof.csv", OUT/"ml/paired_median_ratios_oof.csv", OUT/"ml/median_ratios_metadata.json",
             OUT/"ml/metadata.json", OUT/"ml/segment_metadata.json", OUT/"ml/scores_oof.csv",
             OUT/"ml/boosting_tuned.txt", OUT/"ml/shap_holdout.npz", *PREDICTIONS.values(),
             OUT/"prompt_audit/cohort_contracts.csv",OUT/"prompt_audit/verified_input_hashes.csv",OUT/"prompt_audit/systems.json",
             remote.REMOTE/"billing_reconciliation.json", remote.REMOTE/"score_only_sensitivity.csv", SEALED/"attempts.jsonl",
             *[p for p in (OUT/"deepseek").glob("*") if p.is_file() and p.suffix.lower() in {".csv",".json",".jsonl",".md"}],
             *freeze_paths(),
             *format_hypotheses.freeze_paths(),
             SEALED/"code.zip", SEALED/"packages.txt", *sources]
    manifest = {"schema": 1, "utc": now(), "journal": audit, "files": {
        p.relative_to(ROOT).as_posix():digest(p) for p in files}}
    write_once(MANIFEST,json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    return manifest


def verify(require_release=False):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        if digest(ROOT/name) != expected:
            raise ValueError(f"File differs from the pre-release freeze: {name}")
    marker = SEALED/"release.json"
    if require_release and not marker.exists():
        raise ValueError("Both signed cohort outcome files must be released before evaluation")
    if marker.exists():
        release_meta = json.loads(marker.read_text())
        approval=json.loads((OUT/"pre_release_review.json").read_text(encoding="utf-8"))
        if (release_meta["freeze_sha256"] != digest(MANIFEST)
                or approval.get("release") is not True or approval.get("freeze_sha256")!=digest(MANIFEST)
                or set(release_meta["labels"])!=set(PREDICTIONS)
                or release_meta["review_sha256"] != digest(OUT/"pre_release_review.json")
                or any(digest(SEALED/f"{k}_y.csv")!=release_meta["labels"][k] for k in PREDICTIONS)):
            raise ValueError("Outcome release provenance differs from the recorded snapshot")
    return manifest


def release():
    verify()
    approval = json.loads((OUT/"pre_release_review.json").read_text(encoding="utf-8"))
    if approval.get("freeze_sha256") != digest(MANIFEST) or approval.get("release") is not True:
        raise ValueError("Missing independent approval of this version of the freeze")
    registered = indexed_csv(DATA/"splits.csv")
    parts = {k:set(registered.index[registered.split.eq(k)]) for k in PREDICTIONS}
    needed = set.union(*parts.values())
    table = sheet()
    occurrences, outcomes = Counter(), {}
    for row in range(2, table.nrows):
        original = int(table.cell_value(row,0))
        pseudonym = key("observation",f"{original}/{occurrences[original]}")
        occurrences[original] += 1
        if pseudonym in needed:
            label = table.cell_value(row,24)
            if label not in (0, 1) or pseudonym in outcomes:
                raise ValueError("Unexpected source target")
            outcomes[pseudonym] = int(label)
    if set(outcomes) != needed:
        raise ValueError("Released ID set differs from the two registered cohorts")
    for name, ids in parts.items():
        write_once(SEALED/f"{name}_y.csv", "id,y\n"+"".join(f"{i},{outcomes[i]}\n" for i in sorted(ids)))
    marker = SEALED/"release.json"
    if not marker.exists():
        info = {"utc":now(),"freeze_sha256":digest(MANIFEST),"review_sha256":digest(OUT/"pre_release_review.json"),
                "labels":{name:digest(SEALED/f"{name}_y.csv") for name in parts},
                "counts":{k:len(v) for k,v in parts.items()}}
        write_once(marker,json.dumps(info,indent=2)+"\n")
    print({k:len(v) for k,v in parts.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["freeze","verify","release"])
    args = parser.parse_args()
    {"freeze":freeze,"verify":verify,"release":release}[args.command]()
