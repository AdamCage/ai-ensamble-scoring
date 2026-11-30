"""Build the standalone, allowlisted UCI 350 release archive after custody verification."""

import csv
import hashlib
import io
import json
import re
import tempfile
from decimal import Decimal
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

from markdown_it import MarkdownIt

from research.taiwan.prepare import ROOT, digest
from research.taiwan_multi.custody import ATTEMPTS, FORMS, FREEZE, RELEASE, REPEATS, STORE, Y, jsonl, valid_score, verify

TARGET = ROOT / "results/uci350-public.zip"
ATLAS = "results/taiwan/atlas"
MULTI = "results/taiwan/multi"
REPORT = "results/taiwan/REPORT.html"
REPORT_SOURCE = "public/README.md"
ATLAS_SUFFIXES = {".csv", ".html", ".js", ".png", ".svg", ".json", ".md"}
TEXT_SUFFIXES = {".csv", ".html", ".js", ".svg", ".json", ".md", ".txt"}
ATLAS_PROJECTIONS = {
    "format_hypotheses/tables/direct_answers.csv": (
        "variant", "format", "attempt_number", "status", "scored", "value", "prompt_tokens",
        "completion_tokens", "cost_rub", "inference_latency_ms", "global_calls", "per_applicant_calls",
    ),
    "system_only/tables/global_status.csv": (
        "variant", "model", "external", "original_status", "final_status", "status_basis", "score_0_100",
        "http_status", "finish_reason", "transport_accepted", "visible_content", "global_calls",
        "per_applicant_calls", "latency_ms_including_receipt", "billing_verified", "cost_rub",
        "reserved_rub", "unresolved_reserve_rub", "valid",
    ),
}
MULTI_FILES = (
    "predictions.csv", "controls.csv", "metrics.csv", "paired.csv", "coverage.csv", "stability.csv",
    "agreement.csv", "repeat_agreement.csv", "thresholds.csv", "matrices.csv", "quota_ties.csv",
    "pay_0_slices.csv", "probability_quality.csv", "calibration_bins.csv", "curves.csv", "paired_scores.csv",
    "operations_by_period.csv", "cost_by_prefix.csv", "cost_by_delivery_order.csv", "utility_paired.csv",
    "one_draw_choices.csv", "one_draw_choices_summary.json", "one_draw_choices_catalog.csv",
    "tiebreak_historical.csv", "improvement_options.md", "evaluation_metadata.json", "protocol.md",
)
STATIC_FILES = (
    REPORT_SOURCE, "public/replay.py", "public/protocol.md", "public/prompts.json", "public/environment.txt",
    "research/taiwan_multi/tiebreak.py",
    "data/taiwan/multi/x.csv", "data/taiwan/multi/y.csv",
    "schema/taiwan/README.md", "schema/taiwan/uci_350.json", "schema/taiwan/cpi_2005.csv",
    "schema/taiwan/observed_domains.csv", "schema/taiwan/physical_schema.csv", "schema/taiwan/fresh/card.md",
    "results/taiwan/input_manifest.json", "results/taiwan/features/dictionary.md",
    "results/taiwan/fresh/metrics.csv", "results/taiwan/fresh/thresholds.csv",
    "results/taiwan/fresh/matrices.csv", "results/taiwan/fresh/paired.csv",
    "results/taiwan/fresh/financial_slices.csv", "results/taiwan/fresh/rank_agreement.csv",
    "results/taiwan/fresh/quota_ties.csv", "results/taiwan/fresh/probability_quality.csv",
    "results/taiwan/fresh/disagreement.csv", "results/taiwan/fresh/protocol.md",
    "results/taiwan/system_only/classification_metrics.csv", "results/taiwan/system_only/classification_matrices.csv",
)
PUBLIC_TABLES = (
    "metrics", "paired", "utility_paired", "thresholds", "matrices", "coverage", "stability",
    "repeat_agreement", "agreement", "quota_ties", "pay_0_slices", "probability_quality",
    "calibration_bins", "cost_by_prefix", "cost_by_delivery_order", "operations_by_period",
    "tiebreak_historical", "one_draw_choices",
)
PUBLIC_FIGURES = (
    "prefix_auc", "paired_auc", "top10_ties", "cost_performance", "reader_pr_mean4",
    "reader_distribution_mean4", "calibration_valid_prob", "one_draw_choices",
)
ATTEMPT_FIELDS = ("id", "variant", "repeat", "status", "value", "prompt_tokens", "output_tokens", "cost_rub", "latency_ms")
ATTEMPT_STATUSES = {
    "scored", "invalid_response", "provider_error", "unexpected_model", "transport_error", "timeout",
    "interrupted_no_retry",
}
OPERATIONAL = re.compile(
    r"(?i)\b(?:request_id|provider_request_id|response_id|system_fingerprint|payload_sha256|"
    r"user_sha256|user_json|visible_response|receipt_id|post_start_ns|post_end_ns)\b"
)
SECRET = re.compile(
    r"(?i)\b(?:api[_-]?key|authorization|access[_-]?token)\s*['\x22]?\s*[:=]\s*['\x22]"
    r"[a-z0-9._-]{16,}|\bbearer\s+[a-z0-9._-]{16,}|"
    r"\b(?:sk-or-v1-|sk-proj-|ghp_|github_pat_|chatcmpl[-_]|gen[-_]|req[-_])[a-z0-9_-]{16,}|"
    r"[a-z]:[\\/](?:users|projects)[\\/]"
)


def read_member(name):
    path = ROOT / name
    if not path.is_file() or path.resolve() != path:
        raise ValueError(f"Missing regular file in positive allowlist: {name}")
    return path.read_bytes()


def text(data):
    return data.decode("utf-8-sig")


def encode_json(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()


def csv_bytes(columns, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def projection(name, columns):
    reader = csv.DictReader(io.StringIO(text(read_member(name)), newline=""))
    return csv_bytes(columns, ({key: row[key] for key in columns} for row in reader))


def attempts():
    ids = {row["id"] for row in csv.DictReader(io.StringIO(text(read_member("data/taiwan/multi/x.csv"))))}
    expected = {(ident, form, repeat) for ident in ids for form in FORMS for repeat in REPEATS}
    rows = []
    for source in jsonl(STORE / "responses.jsonl"):
        row = {key: source.get(key) for key in ATTEMPT_FIELDS}
        slot = (row["id"], row["variant"], row["repeat"])
        if slot not in expected or not re.fullmatch(r"[a-f0-9]{32}", row["id"]):
            raise ValueError("Unexpected attempt slot or identifier")
        expected.remove(slot)
        status, value = row["status"], row["value"]
        if status not in ATTEMPT_STATUSES or (status == "scored") != valid_score(row["variant"], value):
            raise ValueError("Invalid public status or score")
        if status != "scored" and value is not None:
            raise ValueError("Unexpected score for failed attempt")
        for key in ("prompt_tokens", "output_tokens", "latency_ms"):
            number = row[key]
            if number is not None and (type(number) is not int or number < 0):
                raise ValueError(f"Invalid numerical field: {key}")
        row["cost_rub"] = None
        if source.get("billing_verified") is True:
            cost = Decimal(source["cost_rub"])
            if not cost.is_finite() or cost < 0:
                raise ValueError("Invalid cost")
            row["cost_rub"] = format(cost, "f")
        rows.append(row)
    if expected or len(rows) != ATTEMPTS:
        raise ValueError("Incomplete public attempt table")
    return csv_bytes(ATTEMPT_FIELDS, sorted(rows, key=lambda row: (row["id"], row["variant"], row["repeat"])))


def json_projection(name, fields):
    source = json.loads(read_member(name))
    return encode_json({key: source[key] for key in fields})


def public_report(source):
    renderer = MarkdownIt("commonmark").enable("table")
    document = renderer.render(text(source))
    prefix = "../../public/"
    document = re.sub(r'(href|src)="(?![a-zA-Z][a-zA-Z0-9+.-]*:|[/#])([^"]+)"',
                      lambda m: f'{m[1]}="{prefix}{m[2]}"', document)
    return ("""<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Исследование ранжирования кредитного риска на UCI 350</title>
<style>
body{margin:2rem auto;padding:0 1rem;max-width:64rem;font:16px/1.6 system-ui,sans-serif;color:#182b30}
a{color:#006766}td,th{padding:.35rem .65rem;border:1px solid #dfe5e2}table{border-collapse:collapse}
img{max-width:100%}pre{overflow:auto;background:#f6f7f5;padding:1rem}
</style>
<main>
<nav><a href="atlas/index.html">Атлас графиков</a> · <a href="atlas/metrics_by_split.html">Метрики по выборкам</a></nav>
""" + document + "</main>\n").encode()


def atlas_payloads():
    atlas = ROOT / ATLAS
    for path in sorted(atlas.rglob("*")):
        if not path.is_file() or path.suffix not in ATLAS_SUFFIXES:
            continue
        rel = path.relative_to(atlas)
        if any(part.startswith((".", "private")) for part in rel.parts):
            continue
        name = path.relative_to(ROOT).as_posix()
        fields = ATLAS_PROJECTIONS.get(rel.as_posix())
        yield name, projection(name, fields) if fields else read_member(name)


class LocalLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        self.links.extend(value for key, value in attrs if key in {"href", "src"} and value)


def audit_contents(files):
    renderer = MarkdownIt("commonmark").enable("table")
    for name, data in files.items():
        path = PurePosixPath(name)
        if path.suffix not in TEXT_SUFFIXES:
            continue
        content = text(data)
        if OPERATIONAL.search(content) or SECRET.search(content):
            raise ValueError(f"Operational or credential-like content in public member: {name}")
        if path.suffix == ".csv":
            reader = csv.DictReader(io.StringIO(content, newline=""))
            columns = set(reader.fieldnames or [])
            fields = {"id", "observation_id", "applicant_id", "local_id"} & columns
            if fields and "group" in columns:
                fields.add("group")
            if fields and any(value and not re.fullmatch(r"[a-f0-9]{32}", value)
                              for row in reader for value in (row[field] for field in fields)):
                raise ValueError(f"Non-pseudonymous identifier in public CSV: {name}")
        if path.suffix not in {".html", ".md"}:
            continue
        parser = LocalLinks()
        parser.feed(renderer.render(content) if path.suffix == ".md" else content)
        for link in parser.links:
            target = urlsplit(link)
            if target.scheme or target.netloc or not target.path:
                continue
            resolved = (ROOT / path.parent / unquote(target.path)).resolve()
            if not resolved.is_relative_to(ROOT) or resolved.relative_to(ROOT).as_posix() not in files:
                raise ValueError(f"Missing public link target: {name} → {link}")
        if name == f"{ATLAS}/metrics_by_split.html":
            audit_metric_links(content, files)


def audit_metric_links(content, files):
    # The metric reader constructs links from inline JSON instead of static anchors.
    marker = re.search(r"const\s+rows\s*=\s*", content)
    if marker is None:
        raise ValueError("Missing embedded table in the public metrics reader")
    rows, _ = json.JSONDecoder().raw_decode(content[marker.end():])
    for row in rows:
        base = row["base"]
        hrefs = [base + row[field] for field in ("table_name", "matrix_name")]
        if row["form"] != "system":
            hrefs.append(base + (row.get("ci_table") or "intervals.csv"))
        hrefs.extend(row[field] for field in ("pr_img", "distribution_img") if row.get(field))
        for href in hrefs:
            target = (ROOT / ATLAS / href).resolve().relative_to(ROOT).as_posix()
            if target not in files:
                raise ValueError(f"Missing metrics reader target: {href}")


def build():
    release = verify()
    review = json.loads(read_member(f"{MULTI}/post_review.json"))
    if review.get("release") is not True or review.get("release_sha256") != digest(RELEASE):
        raise ValueError("The final independent review must approve publication")
    sources = [
        *STATIC_FILES,
        *[f"{MULTI}/{name}" for name in MULTI_FILES],
        *[f"public/tables/{name}.csv" for name in PUBLIC_TABLES],
        *[f"public/figures/{name}.png" for name in PUBLIC_FIGURES],
    ]
    files = {name: read_member(name) for name in sources}
    if hashlib.sha256(files[Y.relative_to(ROOT).as_posix()]).hexdigest() != release["y_sha256"]:
        raise ValueError("Released outcomes changed after custody verification")
    files.update(atlas_payloads())
    files[f"{MULTI}/attempts.csv"] = attempts()
    freeze_bytes = read_member(FREEZE.relative_to(ROOT).as_posix())
    if hashlib.sha256(freeze_bytes).hexdigest() != release["freeze_sha256"]:
        raise ValueError("The reviewed freeze changed during publication")
    signed = json.loads(freeze_bytes)["files"]
    response_name = f"{MULTI}/responses.jsonl"
    prediction_name = f"{MULTI}/predictions.csv"
    if (digest(ROOT / response_name) != signed[response_name]
            or hashlib.sha256(files[prediction_name]).hexdigest() != signed[prediction_name]):
        raise ValueError("Response or prediction bytes differ from the reviewed freeze")
    files[f"{MULTI}/registration.json"] = json_projection(f"{MULTI}/registration.json", ("n", "attempts"))
    files[f"{MULTI}/cohort.json"] = json_projection(f"{MULTI}/cohort.json", (
        "snapshot", "source_sha256", "previous_counts", "source_rows", "unused_rows_before_group_and_journal_filter",
        "group_or_journal_excluded_rows", "incomplete_rows_excluded", "eligible_rows", "eligible_groups",
        "selected_rows", "selected_groups", "seed", "selection_rule", "columns", "payload_fields",
        "undefined_derived_counts", "x_sha256",
    ))
    files[f"{MULTI}/controls_metadata.json"] = json_projection(f"{MULTI}/controls_metadata.json", (
        "n", "groups", "overlap_ids", "overlap_groups", "train", "features", "features_full", "versions",
    ))
    files[f"{MULTI}/runtime.json"] = json_projection(f"{MULTI}/runtime.json", (
        "attempted", "terminal", "scored", "status_counts", "max_active_posts", "elapsed_seconds", "unpriced",
        "confirmed_rub", "branch_upper_rub", "project_upper_rub", "branch_limit_rub", "project_limit_rub",
    ))
    files[f"{MULTI}/post_review.json"] = encode_json({
        "release": True, "replay": "public/replay.py", "comparison_table": f"{MULTI}/paired.csv",
    })
    files["results/taiwan/fresh/cohort.json"] = json_projection("results/taiwan/fresh/cohort.json", (
        "snapshot", "source_sha256", "source_rows", "old_split_counts", "initial_unused_rows",
        "eligible_rows", "eligible_groups", "fresh_rows", "fresh_groups",
    ))
    files["results/taiwan/fresh/catalog.json"] = json_projection("results/taiwan/fresh/catalog.json", (
        "version", "model", "route", "fields", "payload_templates", "source_attribution",
    ))
    files["results/taiwan/fresh/dispatch_summary.json"] = json_projection(
        "results/taiwan/fresh/dispatch_summary.json", (
            "n_observations", "n_terminal", "full_valid_quorum", "n_unconfirmed_billing", "elapsed_seconds",
            "confirmed_cost_rub_exact", "unconfirmed_reserves_rub", "fresh_conservative_upper_rub",
            "project_conservative_upper_rub", "status_counts",
        )
    )
    fresh_scores = "results/taiwan/fresh/paired_scores.csv"
    files[fresh_scores] = projection(
        fresh_scores, ("id", "y", "group", "expert", "ensemble", "valid_forms")
    )
    files[REPORT] = public_report(files[REPORT_SOURCE])
    audit_contents(files)
    inventory = {name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                 for name, data in sorted(files.items())}
    with tempfile.TemporaryDirectory(prefix="uci350-public-", dir=TARGET.parent) as temp:
        working = Path(temp) / TARGET.name
        with ZipFile(working, "w", ZIP_DEFLATED, compresslevel=5) as archive:
            for name in sorted(files):
                archive.writestr(name, files[name])
            archive.writestr("CONTENTS.json", encode_json(inventory))
        if working.stat().st_size >= 2_000_000_000:
            raise ValueError("Public release exceeds the GitHub asset limit")
        with ZipFile(working) as archive:
            if set(archive.namelist()) != {*inventory, "CONTENTS.json"} or archive.testzip() is not None:
                raise ValueError("Public ZIP failed integrity verification")
        working.replace(TARGET)
    with TARGET.open("rb") as file:
        sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    print(f"{TARGET} · {len(files)} members · {TARGET.stat().st_size} bytes · SHA-256 {sha256}")


if __name__ == "__main__":
    build()
