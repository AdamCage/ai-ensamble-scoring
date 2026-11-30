"""Evaluate the registered repeated direct formats after the signed outcome release."""
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import auc, brier_score_loss, log_loss, precision_recall_curve

from research.evaluate import N_BOOTSTRAP, SEED, compare_auc, indexed_csv, metrics, require_ids
from research.taiwan.classification_atlas import plan

DATA = Path("data/taiwan/multi")
OUT = Path("results/taiwan/multi")
FORMS = ("probability", "binary", "ordinal5", "ordinal10")
REPEATS = (1, 2, 3, 4)
CONTROLS = ("expert", "boosting", "logistic", "boosting_full", "logistic_full")
PRIMARY_BOUND = 0.02
FINAL = "mean4"
STRICT = "strict_16"
DIRECT = [f"{form}_r{i}" for form in FORMS for i in REPEATS]
PER_FORMAT = [f"{form}_k{i}" for form in FORMS for i in REPEATS]
MEANS = [f"mean{i}" for i in REPEATS]
MODELS = [*MEANS, STRICT, *PER_FORMAT, *CONTROLS]
BOUNDS = {"probability": (0, 1), "binary": (0, 1), "ordinal5": (1, 5), "ordinal10": (1, 10)}


def aligned(x, forecasts, controls, labels):
    for frame, name in ((forecasts, "Predictions"), (controls, "Controls"), (labels, "Released outcomes")):
        if not frame.index.is_unique:
            raise ValueError(f"{name}: duplicate observation IDs")
        require_ids(frame, x.index, name)
    if (not x.index.is_unique or x.group.isna().any() or not x.group.is_unique
            or set(labels.y.unique()) != {0, 1}):
        raise ValueError("Invalid group structure or outcomes")
    if "group" in forecasts and not forecasts.group.equals(x.loc[forecasts.index, "group"]):
        raise ValueError("Forecast groups differ from the frozen cohort")
    if not np.isfinite(controls[list(CONTROLS)].to_numpy(dtype=float)).all() or not controls.expert.between(0, 1).all():
        raise ValueError("Invalid control values")
    table = x[["group", "PAY_0"]].join(labels[["y"]]).join(controls[list(CONTROLS)])
    for name in CONTROLS[1:]:
        table[name] = expit(table[name].to_numpy(dtype=float))
    raw = forecasts.loc[x.index, DIRECT].astype(float)
    normalized = raw.copy()
    for form in FORMS:
        low, high = BOUNDS[form]
        for repeat in REPEATS:
            name = f"{form}_r{repeat}"
            values = raw[name].dropna()
            if not values.between(low, high).all() or (form != "probability" and not values.mod(1).eq(0).all()):
                raise ValueError(f"Native value outside locked domain: {name}")
            status = f"{name}_status"
            if status in forecasts and not forecasts.loc[x.index, status].eq("scored").equals(raw[name].notna()):
                raise ValueError(f"Score and status disagree: {name}")
            normalized[name] = (raw[name] - low) / (high - low)
    table["valid_attempts"] = normalized.notna().sum(axis=1)
    table["all16_valid"] = table.valid_attempts.eq(len(DIRECT))
    valid_scores = pd.DataFrame(index=x.index)
    for k in REPEATS:
        prefix = []
        for form in FORMS:
            name = f"{form}_k{k}"
            valid_scores[name] = normalized[[f"{form}_r{i}" for i in range(1, k + 1)]].mean(axis=1)
            prefix.append(name)
        valid_scores[f"mean{k}"] = valid_scores[prefix].mean(axis=1, skipna=False)
    valid_scores[STRICT] = valid_scores[FINAL].where(table.all16_valid)
    # Canonicalize arithmetic ties in rational scales and averages.
    table = table.join(valid_scores.round(12).apply(lambda score: score.fillna(table.expert)))
    return table, raw, normalized, valid_scores


def rank_agreement(left, right):
    matched = pd.concat([left, right], axis=1).dropna()
    a, b = matched.iloc[:, 0], matched.iloc[:, 1]
    varied = len(matched) >= 2 and a.nunique() > 1 and b.nunique() > 1
    return {
        "n_common": len(matched),
        "exact_agreement": a.eq(b).mean(),
        "mean_absolute_difference": (a - b).abs().mean(),
        "spearman": spearmanr(a, b).statistic if varied else np.nan,
        "kendall_tau_b": kendalltau(a, b, variant="b").statistic if varied else np.nan,
    }


def stability_tables(normalized, valid_scores):
    stability, repeat_pairs = [], []
    for form in FORMS:
        cols = [f"{form}_r{k}" for k in REPEATS]
        rows = normalized[cols]
        valid = rows.notna().sum(axis=1)
        full = rows.loc[valid.eq(4)]
        pairs = []
        for left, right in combinations(REPEATS, 2):
            result = rank_agreement(rows[f"{form}_r{left}"], rows[f"{form}_r{right}"])
            pairs.append({"format": form, "repeat_a": left, "repeat_b": right, **result})
        repeat_pairs.extend(pairs)
        matches = sum(p["exact_agreement"] * p["n_common"] for p in pairs if p["n_common"])
        common = sum(p["n_common"] for p in pairs)
        stability.append({
            "format": form, "n": len(rows), "at_least_two_valid": int(valid.ge(2).sum()),
            "all_four_valid": len(full), "mean_within_sd": rows.std(axis=1, ddof=1).mean(),
            "mean_within_sd_complete": full.std(axis=1, ddof=1).mean(),
            "exact_agreement": matches / common if common else np.nan,
            "all_four_equal": full.nunique(axis=1).eq(1).mean(),
            "pairwise_comparisons": common,
        })
    agreements = []
    for left, right in combinations(FORMS, 2):
        result = rank_agreement(valid_scores[f"{left}_k4"], valid_scores[f"{right}_k4"])
        agreements.append({"left": left, "right": right, **result})
    return pd.DataFrame(stability), pd.DataFrame(repeat_pairs), pd.DataFrame(agreements)


def paired_rows(subset, scope):
    comparisons = {
        FINAL: [*MEANS[:-1], *CONTROLS, STRICT, *[f"{form}_k4" for form in FORMS]],
        "mean1": [f"{form}_k4" for form in FORMS],
        **{f"{form}_k{k}": list(dict.fromkeys([f"{form}_k1", f"{form}_k{k-1}"]))
           for form in FORMS for k in (2, 3, 4)},
    }
    for candidate, controls in comparisons.items():
        for row in compare_auc(subset, candidate, controls, scope):
            reference = row["control"]
            primary = scope == "all" and candidate == FINAL and reference in {"mean1", "expert"}
            secondary = scope == "all" and candidate == FINAL and reference in {"logistic_full", "boosting_full"}
            boundary = PRIMARY_BOUND if primary and reference == "expert" else 0
            status = "registered_primary" if primary else "key_secondary" if secondary else "exploratory"
            lo, hi = row.get("ci_low", np.nan), row.get("ci_high", np.nan)
            row.update(primary=primary, status=status, effect_boundary=boundary,
                       decision=("insufficient_outcomes_or_groups" if not np.isfinite(lo) else
                                 "above_boundary" if lo > boundary else
                                 "below_boundary" if hi < boundary else "inconclusive"))
            yield row


def tie_capture(sub, model):
    score = sub[model].to_numpy(dtype=float)
    y = sub.y.to_numpy()
    k = math.ceil(.10 * len(y))
    cutoff = float(np.partition(score, -k)[-k])
    above, tied = score > cutoff, score == cutoff
    places = k - int(above.sum())
    tie_events = int(y[tied].sum())
    expected_events = int(y[above].sum()) + places * tie_events / int(tied.sum())
    order = np.lexsort((sub.index.to_numpy(dtype=str), -score))
    return {
        "quota": .10, "k": k, "cutoff": cutoff, "above_cutoff": int(above.sum()),
        "ties_at_cutoff": int(tied.sum()), "events_at_cutoff": tie_events, "slots_in_tie": places,
        "expected_events": expected_events, "expected_capture": expected_events / y.sum(),
        "expected_precision": expected_events / k, "lexical_capture": y[order[:k]].sum() / y.sum(),
    }


def payment_status_slices(frame):
    status = pd.to_numeric(frame.PAY_0, errors="coerce")
    valid = status.isin(range(-2, 10))
    for label, selection in (
        ("PAY_0 ≤ 0", valid & status.le(0)), ("PAY_0 > 0", valid & status.gt(0)),
        ("PAY_0 unknown", ~valid),
    ):
        part = frame.loc[selection]
        for model in MODELS:
            row = {"slice": label, "n": len(part), "events": int(part.y.sum()), "model": model}
            if part.y.nunique() == 2:
                v, _, _ = metrics(part.y.to_numpy(), part[model].to_numpy(), part.index.to_numpy(dtype=str))
                yield {**row, "auc": v["auc"], "ap": v["ap"]}
            else:
                yield {**row, "auc": np.nan, "ap": np.nan}


def probability_quality(frame, valid, normalized):
    models = {
        **{f"probability_r{i}": normalized[f"probability_r{i}"] for i in REPEATS},
        **{f"probability_k{i}": valid[f"probability_k{i}"] for i in REPEATS},
    }
    ranking, reliability = [], []
    for model, p in models.items():
        p = p.dropna()
        y = frame.loc[p.index, "y"]
        row = {"model": model, "scope": "valid_probability_only", "n": len(p), "events": int(y.sum()),
               "coverage": len(p) / len(frame), "mean_forecast": p.mean(), "observed_rate": y.mean()}
        if len(p):
            row.update(brier=brier_score_loss(y, p), log_loss=log_loss(y, p, labels=[0, 1]))
        ranking.append(row)
        grid = pd.cut(p, np.linspace(0, 1, 11), include_lowest=True, labels=False)
        for bin_id in range(10):
            part = grid.eq(bin_id)
            yy, pp = y.loc[part], p.loc[part]
            reliability.append({"model": model, "bin": bin_id, "left": bin_id / 10,
                                "right": (bin_id + 1) / 10, "n": len(pp), "events": int(yy.sum()),
                                "mean_forecast": pp.mean(), "observed_rate": yy.mean()})
    return ranking, reliability


def deliver(frame, normalized, valid, output):
    output.mkdir(parents=True, exist_ok=True)
    curves, ranking, thresholds, matrices, paired, coverage = [], [], [], [], [], []
    ties = []
    for name in MODELS:
        available = valid[name].notna() if name in valid else pd.Series(True, index=frame.index)
        coverage.append({"model": name, "valid": int(available.sum()), "n": len(frame),
                         "coverage": available.mean(), "fallback": int((~available).sum())})
    for scope, sub in (("all", frame), ("all16_valid", frame.loc[frame.all16_valid])):
        paired.extend(paired_rows(sub, scope))
        if sub.y.nunique() != 2:
            continue
        y = sub.y.to_numpy()
        ids = sub.index.to_numpy(dtype=str)
        for model in MODELS:
            score = sub[model].to_numpy()
            estimates, curve, _ = metrics(y, score, ids)
            precision, recall, _ = precision_recall_curve(y, score)
            counts = sub[model].value_counts().to_numpy()
            header = {"scope": scope, "model": model}
            ties.append({**header, "n": len(sub), "events": int(y.sum()), **tie_capture(sub, model)})
            ranking.append({**header, **estimates, "pr_auc": auc(recall, precision),
                            "levels_used": len(counts),
                            "tied_pairs": np.sum(counts * (counts - 1)) / (len(sub) * (len(sub) - 1))})
            curves.append(curve.assign(**header))
            decision, _ = plan(sub, model, decision_point=0.5)(np.ones(len(sub), dtype=int))
            for policy, values in decision.items():
                tn, fp, fn, tp = [values[name] for name in ("TN", "FP", "FN", "TP")]
                denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
                thresholds.append({**header, "policy": policy, "n": len(sub), "events": int(y.sum()), **values,
                                   "flagged": tp + fp, "capture": values["recall"],
                                   "mcc": (tp * tn - fp * fn) / denom if denom else np.nan,
                                   "lift": values["precision"] / y.mean()})
                for actual, predicted, count, actual_total, predicted_total in (
                    (0, 0, tn, tn + fp, tn + fn), (0, 1, fp, tn + fp, fp + tp),
                    (1, 0, fn, fn + tp, tn + fn), (1, 1, tp, fn + tp, fp + tp),
                ):
                    matrices.append({**header, "policy": policy, "actual": actual, "predicted": predicted,
                                     "count": count, "share_actual": count / actual_total,
                                     "share_predicted": count / predicted_total if predicted_total else np.nan})
    stability, repeat_pairs, agreement = stability_tables(normalized, valid)
    proper, reliability = probability_quality(frame, valid, normalized)
    for name, records in (("metrics", ranking), ("thresholds", thresholds), ("matrices", matrices),
                          ("paired", paired), ("coverage", coverage), ("stability", stability),
                          ("repeat_agreement", repeat_pairs), ("agreement", agreement),
                          ("quota_ties", ties), ("pay_0_slices", list(payment_status_slices(frame))),
                          ("probability_quality", proper), ("calibration_bins", reliability)):
        pd.DataFrame(records).to_csv(output / f"{name}.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(output / "curves.csv", index=False)
    frame.join(normalized).to_csv(output / "paired_scores.csv")


def main():
    from research.taiwan_multi.custody import verify

    verify()
    files = [DATA / "x.csv", OUT / "predictions.csv", OUT / "controls.csv", DATA / "y.csv"]
    tables = [indexed_csv(path) for path in files]
    if len(tables[0]) != 1000:
        raise ValueError("The registered cohort must have 1,000 observations")
    frame, _raw, normalized, valid = aligned(*tables)
    deliver(frame, normalized, valid, OUT)
    (OUT / "evaluation_metadata.json").write_text(json.dumps({
        "n": len(frame), "events": int(frame.y.sum()), "all16_valid_n": int(frame.all16_valid.sum()),
        "primary": [{"candidate": FINAL, "control": "mean1", "minimum_auc_gain": 0},
                    {"candidate": FINAL, "control": "expert", "minimum_auc_gain": PRIMARY_BOUND}],
        "seed": SEED, "paired_bootstrap_draws": N_BOOTSTRAP,
        "input_sha256": {path.as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
        "fixed_decisions": {"score": 0.5, "high_risk_quotas": [0.05, 0.10, 0.20], "ties": "lexical ascending id"},
        "fallback": "Expert only when any format lacks even one valid output in the prefix; strict requires all 16.",
        "score_units": "normalized risk ranks; sigmoid of ML margin is the fixed threshold scale",
        "tie_handling": "ROC-AUC assigns half credit to tied event/control pairs; quota ties also have a uniform expected capture sensitivity",
        "equal_nominal_call_count": "mean1 compared with each four-repeat single format",
        "proper_scoring": "Brier, log loss and reliability use only observed direct probabilities and means thereof",
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
