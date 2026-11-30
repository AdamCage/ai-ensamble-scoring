"""Replay the frozen confirmatory evaluation using released outcomes."""
import argparse
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve

from research import llm as llm_protocol

SEED = 20261130
N_BOOTSTRAP = 2000
N_HOLDOUT = 1000
ML_CONTROL = "cat_econ_tuned"
EXPERT = "expert_rule"
QUOTAS = (0.05, 0.10, 0.20)
PRODUCT_MODELS = ("cat_cash_to_revolving", "cat_mixed_to_revolving")


def catalog_digest(runner):
    sample = {"features": dict.fromkeys(llm_protocol.FIELDS)}
    catalog = [(name, llm_protocol.render(sample, name)[1])
               for name in sorted(llm_protocol.variants_for(runner))]
    return hashlib.sha256(llm_protocol.canonical([runner, catalog]).encode()).hexdigest()


def indexed_csv(path):
    frame = pd.read_csv(path, dtype={"id": "string"})
    if frame.id.isna().any() or frame.id.str.strip().ne(frame.id).any():
        raise ValueError(f"{path}: missing or malformed ID")
    return frame.set_index("id", verify_integrity=True).sort_index()


def require_ids(frame, ids, name):
    extra = frame.index.difference(ids)
    missing = ids.difference(frame.index)
    if len(extra) or len(missing):
        raise ValueError(f"{name}: {len(extra)} unexpected and {len(missing)} missing IDs")


def close_score(actual, expected, field, nullable=False):
    if expected is None and nullable and actual is None:
        return
    if (expected is None or type(actual) not in (int, float)
            or not math.isfinite(actual) or not 0 <= actual <= 1
            or not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12)):
        raise ValueError(f"Inconsistent LLM score: {field}")


def llm_scores(path, runner="local", variants=None):
    decoded = []
    if variants is None:
        variants = llm_protocol.variants_for(runner)
    for record in llm_protocol.read_jsonl(path):
        if record.get("runner") != runner:
            raise ValueError(f"{path}: LLM runner tag differs from the selected runner")
        identifier = record["observation_id"]
        if not isinstance(identifier, str) or not identifier or identifier.strip() != identifier:
            raise ValueError("Malformed LLM ID")
        expert = record["expert"]
        close_score(expert, expert, "expert")
        row = {"id": identifier, "llm_expert": expert}
        raw = record["components"]
        fallback = record["components_fallback"]
        if set(raw) != set(variants) or set(fallback) != set(variants):
            raise ValueError("LLM components differ from frozen variants")
        for key in variants:
            score = raw[key]
            close_score(score, score, key, nullable=True)
            close_score(fallback[key], expert if score is None else score, f"{key} fallback")
            row[f"llm/{key}/valid"] = score
            row[f"llm/{key}/fallback"] = fallback[key]
        for form in ("json", "text"):
            values = [raw[key] for key in variants if key.endswith("/" + form)]
            valid = [value for value in values if value is not None]
            scores = record[form]
            expected = sum(valid) / len(valid) if len(valid) == len(values) else None
            close_score(scores["mean_valid"], expected, f"{form}.mean_valid", nullable=True)
            close_score(scores["mean_fallback"], expert if expected is None else expected,
                        f"{form}.mean_fallback")
            row[f"llm/{form}/valid"] = scores["mean_valid"]
            row[f"llm/{form}/fallback"] = scores["mean_fallback"]
            vote = sum(value >= 0.5 for value in valid) / len(values) if expected is not None else None
            quorum = sum(valid) / len(valid) if valid else expert
            spread = max(valid) - min(valid) if expected is not None else None
            expected_policy = {
                "vote_valid": vote,
                "vote_fallback": vote if vote is not None else int(expert >= 0.5),
                "mean_quorum_one": quorum,
                "spread": spread,
            }
            for name, value in expected_policy.items():
                close_score(scores[name], value, f"{form}.{name}", nullable=True)
            row[f"llm/{form}/vote/valid"] = vote
            row[f"llm/{form}/vote/fallback"] = scores["vote_fallback"]
            row[f"llm/{form}/quorum_one/valid"] = quorum if valid else None
            row[f"llm/{form}/quorum_one/fallback"] = quorum
            row[f"llm/{form}/spread"] = spread
        decoded.append(row)
    if not decoded:
        raise ValueError("LLM score file is empty")
    return pd.DataFrame(decoded).set_index("id", verify_integrity=True).sort_index()


def blind_tables(splits, ml_path, llm_path, runner="local"):
    split = indexed_csv(splits)
    holdout = split.loc[split.split.eq("holdout")]
    dev = split.loc[split.split.eq("dev")]
    if len(holdout) != N_HOLDOUT or not 0 < len(dev) <= 30000:
        raise ValueError("Expected 1,000 holdout IDs and 1–30,000 development IDs")
    if "fold" in dev and (dev.fold.isna().any() or dev.fold.nunique() != 5
                          or dev.groupby("group").fold.nunique().max() != 1):
        raise ValueError("Development manifest is not five group-disjoint folds")
    if (dev.group.isna().any() or holdout.group.isna().any()
            or dev.group.isin(holdout.group).any()):
        raise ValueError("Missing groups or group overlap between dev and holdout")
    ml = indexed_csv(ml_path)
    llm = llm_scores(llm_path, runner)
    for name, table in (("ML scores", ml), ("LLM scores", llm)):
        require_ids(table, holdout.index, name)
    if not np.isfinite(ml.to_numpy(dtype=float)).all():
        raise ValueError("ML score table contains missing or nonfinite values")
    if not {EXPERT, ML_CONTROL}.issubset(ml.columns):
        raise ValueError("ML score table lacks a locked comparator")
    if not np.allclose(ml[EXPERT], llm.llm_expert, rtol=0, atol=1e-12):
        raise ValueError("LLM fallback and ML expert rule scores differ")
    return holdout[["group"]].join(ml).join(llm), list(ml.columns)


def check_snapshot(seal, role, path):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != seal.get(role):
            raise ValueError(f"{role}: contents differ from the pre-release snapshot")


def blind_product(path, frame, expected_ids=None):
    product = indexed_csv(path)
    if product.empty or len(product.index.difference(frame.index)):
        raise ValueError("Invalid product score IDs")
    if expected_ids is not None:
        require_ids(product, pd.Index(expected_ids, dtype="string"), "Revolving loans product scores")
    if set(product.columns) != set(PRODUCT_MODELS) or not np.isfinite(product.to_numpy(dtype=float)).all():
        raise ValueError("Invalid product scores")
    mixed = frame.loc[product.index, "cat_econ_default"]
    if not np.allclose(mixed, product[PRODUCT_MODELS[1]], rtol=0, atol=1e-12):
        raise ValueError("Mixed product scores differ from the full-population model on these IDs")
    return product


def input_tables(splits, outcomes, ml_path, llm_path, runner="local", product_path=None):
    seal = json.loads((outcomes.parent / "blind_predictions.json").read_text(encoding="utf-8"))
    if (seal.get("runner") != runner or seal.get("llm_catalog") != catalog_digest(runner)):
        raise ValueError("LLM runner or catalog differs from the pre-release snapshot")
    for role, path in (("ml", ml_path), ("llm", llm_path), ("splits", splits),
                       ("attempts", outcomes.parent / "attempts.jsonl")):
        check_snapshot(seal, role, path)
    frame, ml_cols = blind_tables(splits, ml_path, llm_path, runner)
    product = None
    if product_path is not None:
        check_snapshot(seal, "product", product_path)
        product = blind_product(product_path, frame)
    labels = indexed_csv(outcomes)
    require_ids(labels, frame.index, "released outcomes")
    if set(labels.y.unique()) != {0, 1}:
        raise ValueError("Final outcomes must consist of both classes 0 and 1")
    frame = frame.join(labels[["y"]])
    return frame, ml_cols, None if product is None else frame.loc[product.index, ["group", "y"]].join(product)


def metrics(y, scores, ids):
    fpr, tpr, roc_threshold = roc_curve(y, scores)
    precision, recall, pr_threshold = precision_recall_curve(y, scores)
    auc = float(np.trapezoid(tpr, fpr))
    fields = {
        "n": len(y), "events": int(y.sum()), "event_rate": float(y.mean()),
        "auc": auc, "gini": 2 * auc - 1, "ks": float(max(tpr - fpr)),
        "ap": float(average_precision_score(y, scores)),
    }
    curve = pd.concat([
        pd.DataFrame({"curve": "roc", "x": fpr, "y": tpr,
                      "threshold": np.where(np.isfinite(roc_threshold), roc_threshold, np.nan)}),
        pd.DataFrame({"curve": "pr", "x": recall, "y": precision,
                      "threshold": np.r_[pr_threshold, np.nan]}),
    ], ignore_index=True)
    order = np.lexsort((ids, -scores))
    quotas = []
    for quota in QUOTAS:
        n = math.ceil(quota * len(y))
        events = int(y[order[:n]].sum())
        quotas.append({"quota": quota, "selected": n, "events_selected": events,
                       "capture": events / y.sum(), "bad_rate": events / n,
                       "lift": (events / n) / y.mean()})
    return fields, curve, quotas


def weighted_auc_plan(y, score):
    order = np.argsort(score, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(score[order])) + 1]
    positive = y[order].astype(float)

    def auc(weights):
        w = weights[order]
        pos = np.add.reduceat(w * positive, starts)
        neg = np.add.reduceat(w * (1 - positive), starts)
        return float(np.sum(pos * (np.cumsum(neg) - 0.5 * neg)) / (pos.sum() * neg.sum()))

    return auc


def compare_auc(frame, candidate, controls, scope, confirmatory=False):
    y = frame.y.to_numpy()
    if len(np.unique(y)) != 2 or frame.group.nunique() < 2:
        for control in controls:
            yield {"scope": scope, "candidate": candidate, "control": control, "n": len(y),
                   "events": int(y.sum()), "decision": "insufficient_outcomes_or_groups"}
        return
    scores = frame[[candidate, *controls]]
    plans = [weighted_auc_plan(y, scores[col].to_numpy()) for col in scores]
    groups, unique = pd.factorize(frame.group, sort=True)
    weights = np.ones(len(y))
    observed = [plan(weights) for plan in plans]
    rng = np.random.default_rng(SEED)
    distribution = []
    for _ in range(N_BOOTSTRAP):
        counts = np.bincount(rng.integers(len(unique), size=len(unique)), minlength=len(unique))
        weights = counts[groups]
        if weights[y == 0].sum() and weights[y == 1].sum():
            boot = np.array([plan(weights) for plan in plans])
            distribution.append(boot[0] - boot[1:])
    if not distribution:
        raise ValueError("All bootstrap draws had a single outcome class")
    bounds = np.quantile(distribution, [0.025, 0.975], axis=0)
    for index, control in enumerate(controls):
        boundary = 0.02 if confirmatory and control == EXPERT else 0.0
        low, high = map(float, bounds[:, index])
        yield {
            "scope": scope, "candidate": candidate, "control": control, "n": len(y),
            "events": int(y.sum()), "groups": len(unique), "valid_replicates": len(distribution),
            "auc_candidate": observed[0], "auc_control": observed[index + 1],
            "delta_auc": observed[0] - observed[index + 1], "ci_low": low, "ci_high": high,
            "effect_boundary": boundary,
            "status": "confirmatory" if confirmatory else "exploratory",
            "decision": ("above_boundary" if low > boundary else
                         "below_boundary" if high < boundary else "inconclusive"),
        }


def top_ids(score, quota):
    ranked = score.sort_index().sort_values(ascending=False, kind="stable")
    return ranked.index[:math.ceil(len(ranked) * quota)]


def agreement(frame, columns):
    for left, right in combinations(columns, 2):
        joint = frame[[left, right]].dropna()
        a, b = joint[left], joint[right]
        variation = a.nunique() > 1 and b.nunique() > 1
        row = {
            "left": left, "right": right, "n_common": len(joint),
            "events_common": int(frame.loc[joint.index, "y"].sum()),
            "coverage": len(joint) / len(frame),
            "spearman": spearmanr(a, b).statistic if variation else np.nan,
            "kendall_tau_b": kendalltau(a, b, variant="b").statistic if variation else np.nan,
            "left_tie_share": a.duplicated(keep=False).mean() if len(a) else np.nan,
            "right_tie_share": b.duplicated(keep=False).mean() if len(b) else np.nan,
        }
        for quota in QUOTAS:
            a_top, b_top = top_ids(a, quota), top_ids(b, quota)
            overlap = len(a_top.intersection(b_top)) / len(a_top) if len(a_top) else np.nan
            yield {**row, "quota": quota, "top_k_overlap": overlap}


def spread_slices(frame, ml_control=ML_CONTROL):
    for form in ("json", "text"):
        spread = frame[f"llm/{form}/spread"]
        filters = {
            "tied": spread.eq(0), "(0,0.10]": spread.gt(0) & spread.le(0.10 + 1e-12),
            "(0.10,0.25]": spread.gt(0.10 + 1e-12) & spread.le(0.25 + 1e-12),
            "(0.25,1]": spread.gt(0.25 + 1e-12), "unavailable": spread.isna(),
        }
        for name, mask in filters.items():
            subset = frame.loc[mask]
            row = {
                "form": form, "spread_group": name, "n": len(subset), "events": int(subset.y.sum()),
                "bad_rate": subset.y.mean(), "fraction_of_pool": len(subset) / len(frame),
            }
            if subset.y.nunique() == 2:
                weights = np.ones(len(subset))
                for score in (f"llm/{form}/fallback", EXPERT, ml_control):
                    row[f"auc_{score}"] = weighted_auc_plan(subset.y.to_numpy(), subset[score].to_numpy())(weights)
            yield row


def coverage_quality(frame, ml_control=ML_CONTROL):
    for form in ("json", "text"):
        spread = frame[f"llm/{form}/spread"]
        for limit in (0.0, 0.10, 0.25, 0.50, 1.0):
            subset = frame.loc[spread.le(limit + 1e-12)]
            y = subset.y.to_numpy()
            enough = len(np.unique(y)) == 2
            for score in (f"llm/{form}/valid", EXPERT, ml_control):
                auc = weighted_auc_plan(y, subset[score].to_numpy())(np.ones(len(y))) if enough else np.nan
                yield {"form": form, "max_spread": limit, "model": score, "n": len(subset),
                       "events": int(y.sum()), "coverage": len(subset) / len(frame), "auc": auc}


def case_ids(frame, ml_control=ML_CONTROL):
    mean = "llm/json/valid"
    spread = "llm/json/spread"
    common = frame.loc[frame[mean].notna()].copy()
    common["llm_top10"] = common.index.isin(top_ids(common[mean], 0.10))
    common["ml_top10"] = common.index.isin(top_ids(common[ml_control], 0.10))
    common["llm_pct"] = common[mean].rank(pct=True)
    common["ml_pct"] = common[ml_control].rank(pct=True)
    common["rank_gap"] = (common.llm_pct - common.ml_pct).abs()
    cols = ["y", mean, spread, ml_control, "llm_top10", "ml_top10", "llm_pct", "ml_pct", "rank_gap"]
    cases = []
    for model in ("llm", "ml"):
        other = "ml" if model == "llm" else "llm"
        separate = common[f"{model}_top10"] & ~common[f"{other}_top10"]
        for label in (0, 1):
            eligible = common.loc[separate & common.y.eq(label), cols]
            ranked = eligible.sort_index().sort_values("rank_gap", ascending=False, kind="stable").head(12)
            cases.append(ranked.assign(case=f"{model}_only_top10_y{label}", eligible_n=len(eligible)))
    return pd.concat(cases)


def charts(curves, quotas, coverage, spreads, out, ml_control=ML_CONTROL, ml_control_label="Tuned CatBoost"):
    from plotly import graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=2, cols=2, subplot_titles=("ROC", "Precision–recall", "Capture by quota",
                                                        "Outcome rate by disagreement"))
    models = {
        "llm/json/fallback": ("JSON ensemble", "#205493"),
        EXPERT: ("Expert rule", "#bb5b31"),
        ml_control: (ml_control_label, "#188078"),
    }
    for name, (label, color) in models.items():
        points = curves.loc[curves.scope.eq("whole") & curves.model.eq(name)]
        for kind, column in (("roc", 1), ("pr", 2)):
            path = points.loc[points.curve.eq(kind)]
            fig.add_trace(go.Scatter(x=path.x, y=path.y, name=label, legendgroup=name,
                                     showlegend=column == 1, line={"color": color}), row=1, col=column)
        path = quotas.loc[quotas.scope.eq("whole") & quotas.model.eq(name)]
        fig.add_trace(go.Scatter(x=path.quota, y=path.capture, mode="lines+markers", name=label,
                                 legendgroup=name, showlegend=False, line={"color": color}), row=2, col=1)
    for form in ("json", "text"):
        path = spreads.loc[spreads.form.eq(form)]
        covered = coverage.loc[coverage.model.eq(f"llm/{form}/valid"), "coverage"].iloc[0]
        fig.add_trace(go.Bar(x=path.spread_group, y=path.bad_rate, customdata=path.n,
                             name=f"{form.upper()} ({covered:.0%} covered)",
                             hovertemplate="%{x}<br>Outcome rate: %{y:.1%}<br>n: %{customdata}"), row=2, col=2)
    fig.update_xaxes(title_text="False positive rate", row=1, col=1)
    fig.update_xaxes(title_text="Recall", row=1, col=2)
    fig.update_xaxes(title_text="Flagged share", tickformat=".0%", row=2, col=1)
    fig.update_yaxes(title_text="True positive rate", row=1, col=1)
    fig.update_yaxes(title_text="Precision", row=1, col=2)
    fig.update_yaxes(title_text="Share of events captured", tickformat=".0%", row=2, col=1)
    fig.update_yaxes(title_text="Outcome rate", tickformat=".0%", row=2, col=2)
    fig.update_layout(height=720, template="plotly_white", margin={"t": 55})
    fig.write_html(out / "diagnostics.html")


def evaluate(frame, ml_columns, out, variants=llm_protocol.VARIANTS, product=None, *,
             ml_control=ML_CONTROL, ml_control_label="Tuned CatBoost", confirmatory=None):
    metrics_rows, curves, quota_rows, coverage_rows, comparisons = [], [], [], [], []
    controls = [EXPERT, ml_control]
    means = [f"llm/{form}/valid" for form in ("json", "text")]
    components = [f"llm/{key}/valid" for key in variants]
    by_form = {form: [f"llm/{key}/valid" for key in variants if key.endswith("/" + form)]
               for form in ("json", "text")}
    scopes = {
        "whole": (frame, [*ml_columns, *[col for col in frame if col.endswith("/fallback")]]),
        "json_common_valid": (frame.loc[frame["llm/json/valid"].notna()],
                              [*controls, means[0], *by_form["json"], "llm/json/vote/valid"]),
        "text_common_valid": (frame.loc[frame["llm/text/valid"].notna()],
                              [*controls, means[1], *by_form["text"], "llm/text/vote/valid"]),
        "format_common_valid": (frame.dropna(subset=means), [*means, *components]),
    }
    if product is not None:
        scopes["cash_to_revolving"] = (product, list(PRODUCT_MODELS))
    for col in frame:
        if col.endswith("/valid"):
            subset = frame.loc[frame[col].notna()]
            coverage_rows.append({"model": col, "covered": len(subset), "total": len(frame),
                                  "coverage": len(subset) / len(frame), "events_covered": int(subset.y.sum())})
    for scope, (subset, columns) in scopes.items():
        y = subset.y.to_numpy()
        if len(np.unique(y)) != 2:
            metrics_rows.extend({"scope": scope, "model": model, "n": len(y), "events": int(y.sum()),
                                 "status": "insufficient_outcomes"} for model in columns)
            continue
        for model in columns:
            scores = subset[model].to_numpy(dtype=float)
            if not np.isfinite(scores).all():
                raise ValueError(f"Uncovered scores on common pool for {model}")
            fields, curve, quotas = metrics(y, scores, subset.index.to_numpy(dtype=str))
            tags = {"scope": scope, "model": model}
            metrics_rows.append({**tags, **fields, "status": "ok"})
            curves.append(curve.assign(**tags))
            quota_rows.extend({**tags, **item} for item in quotas)
    for control in controls:
        is_confirmatory = confirmatory is None or (confirmatory and control == EXPERT)
        comparisons.extend(compare_auc(frame, "llm/json/fallback", [control], "whole",
                                       confirmatory=is_confirmatory))
    for form in ("json", "text"):
        scope = f"{form}_common_valid"
        comparisons.extend(compare_auc(scopes[scope][0], f"llm/{form}/valid",
                                       controls + by_form[form] + [f"llm/{form}/vote/valid"], scope))
        comparisons.extend(compare_auc(frame, f"llm/{form}/fallback",
                                       [f"llm/{form}/vote/fallback", f"llm/{form}/quorum_one/fallback"], "whole"))
    format_scope = "format_common_valid"
    format_pool = scopes[format_scope][0]
    comparisons.extend(compare_auc(format_pool, means[0], means[1:], format_scope))
    for json_col in by_form["json"]:
        text_col = json_col.removesuffix("/json/valid") + "/text/valid"
        comparisons.extend(compare_auc(format_pool, json_col, [text_col], format_scope))
    if product is not None:
        comparisons.extend(compare_auc(product, PRODUCT_MODELS[0], PRODUCT_MODELS[1:],
                                       "cash_to_revolving"))

    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "paired_scores.csv")
    pd.DataFrame(metrics_rows).to_csv(out / "metrics.csv", index=False)
    curves = pd.concat(curves, ignore_index=True)
    quotas = pd.DataFrame(quota_rows)
    coverage = pd.DataFrame(coverage_rows)
    spreads = pd.DataFrame(spread_slices(frame, ml_control))
    curves.to_csv(out / "roc_pr.csv", index=False)
    quotas.to_csv(out / "top_quota.csv", index=False)
    coverage.to_csv(out / "coverage.csv", index=False)
    spreads.to_csv(out / "spread_slices.csv", index=False)
    pd.DataFrame(coverage_quality(frame, ml_control)).to_csv(out / "coverage_quality.csv", index=False)
    pd.DataFrame(agreement(frame, [*means, *components])).to_csv(out / "agreement.csv", index=False)
    case_ids(frame, ml_control).to_csv(out / "case_ids.csv")
    if product is not None:
        product.to_csv(out / "paired_product_scores.csv")
    pd.DataFrame(comparisons).to_csv(out / "paired_bootstrap.csv", index=False)
    charts(curves, quotas, coverage, spreads, out, ml_control, ml_control_label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outcomes", required=True, type=Path, help="Authorized released id,y CSV")
    parser.add_argument("--splits", type=Path, default=Path("data/splits.csv"))
    parser.add_argument("--ml", type=Path, default=Path("results/ml/scores_holdout.csv"))
    parser.add_argument("--llm", type=Path)
    parser.add_argument("--runner", choices=("local", "routerai"), default="local")
    parser.add_argument("--product", type=Path, help="Pre-release-sealed product prediction CSV")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.runner == "routerai" and args.llm is None:
        parser.error("--runner routerai requires an explicit --llm path")
    if args.llm is None:
        args.llm = Path("results/llm/predictions.jsonl")
    if args.out is None:
        args.out = Path("results/evaluation" if args.runner == "local" else "results/evaluation_routerai")
    metadata_path = args.out / "metadata.json"
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        if previous.get("runner") != args.runner or ("product" in previous.get("roles", ())) != bool(args.product):
            parser.error("Use a separate output directory for this runner or product scope")
    inputs = (args.splits, args.outcomes, args.ml, args.llm)
    frame, ml_cols, product = input_tables(*inputs, runner=args.runner, product_path=args.product)
    evaluate(frame, ml_cols, args.out, llm_protocol.variants_for(args.runner), product)
    roles = {"splits": args.splits, "outcomes": args.outcomes, "ml": args.ml, "llm": args.llm,
             "attempts": args.outcomes.parent / "attempts.jsonl"}
    if args.product is not None:
        roles["product"] = args.product
    metadata_path.write_text(json.dumps({
        "seed": SEED, "bootstrap_draws": N_BOOTSTRAP, "interval": "95% percentile",
        "runner": args.runner, "llm_catalog": catalog_digest(args.runner), "roles": list(roles),
        "unit": "duplicate group", "tie_order": "lexical ascending observation ID",
        "primary": "whole: llm/json/fallback minus expert_rule, boundary 0.02",
        "secondary": "whole: llm/json/fallback minus cat_econ_tuned, boundary 0",
        "input_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in roles.values()},
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
