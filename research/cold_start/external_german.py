"""Procedural holdout for the UCI South German Credit learning curves."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SOURCE = "0b40d40eb7321693d559e247a556f88a6cc8df8489c3cb2ae084db7592584551"
FILE = "5f363343f356ca38a0236baab849e472846399b2176ccc5bd686483dd8a7562f"
CHECKPOINT = "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
PROTOCOL = Path(__file__).resolve().parents[2] / "public/cold-start/external/PROTOCOL.md"
FROZEN_WORK_FILES = (
    "passport.json", "environment.json", "split.csv", "development.csv", "holdout_inputs.csv",
    "holdout_outcomes.csv", "contexts.csv.gz", "predictions.csv.gz",
)
BUDGETS = (25, 50, 100, 200, 400)
SEEDS = tuple(range(20261203, 20261213))
COMMON = ["term", "payment_burden", "employment_risk"]
EXPANDED = ["log_amount", "verw", "sparkont", "buerge", "weitkred"]
HISTORY = ["laufkont", "moral", "bishkred"]
SETS = {"common": COMMON, "expanded": COMMON + EXPANDED,
        "history": COMMON + EXPANDED + HISTORY}
VALID_CODES = {"verw": (0, 10), "sparkont": (1, 5), "buerge": (1, 3),
               "weitkred": (1, 3), "laufkont": (1, 4), "moral": (0, 4),
               "bishkred": (1, 4)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def features(raw):
    x = pd.DataFrame({
        "term": raw.laufzeit.where(raw.laufzeit > 0),
        "payment_burden": 5 - raw.rate.where(raw.rate.between(1, 4)),
        "employment_risk": 6 - raw.beszeit.where(raw.beszeit.between(1, 5)),
        "log_amount": np.log1p(raw.hoehe.where(raw.hoehe > 0)),
    })
    for field, (low, high) in VALID_CODES.items():
        x[field] = raw[field].where(raw[field].between(low, high), -1).astype(int).astype(str)
    return x


def prepare(archive, work):
    if digest(archive) != SOURCE:
        raise ValueError("Unexpected UCI archive")
    with zipfile.ZipFile(archive) as bundle, bundle.open("SouthGermanCredit.asc") as source:
        if hashlib.sha256(source.read()).hexdigest() != FILE:
            raise ValueError("Unexpected source file")
        source.seek(0)
        raw = pd.read_csv(source, sep=r"\s+")
    y = raw.pop("kredit").eq(0).astype(int).rename("y")
    groups = pd.util.hash_pandas_object(raw, index=False)
    raw.index = y.index = groups.index = pd.Index([
        hashlib.sha256(f"{FILE}:{line}".encode()).hexdigest()[:20]
        for line in range(1, len(raw) + 1)
    ], name="id")
    folds = pd.Series(-1, index=raw.index, name="fold")
    for fold, (_, valid) in enumerate(StratifiedGroupKFold(
        5, shuffle=True, random_state=739
    ).split(raw, y, groups)):
        folds.iloc[valid] = fold
    test = folds.lt(2)
    assert not set(groups[test]) & set(groups[~test])
    assert folds.ge(0).all() and len(raw) == 1000 and y.sum() == 300
    split = pd.concat([folds, groups.rename("group").map(lambda value: f"{value:016x}")], axis=1)
    split.assign(partition=np.where(test, "holdout", "development")).to_csv(work / "split.csv")
    x = features(raw)
    x[~test].join(y).to_csv(work / "development.csv")
    x[test].to_csv(work / "holdout_inputs.csv")
    y[test].to_csv(work / "holdout_outcomes.csv")
    passport = {"archive_sha256": SOURCE, "data_sha256": FILE, "rules_seed": 739,
                "n_full": len(raw), "exact_predictor_duplicate_rows": int(raw.duplicated(keep=False).sum()),
                "n_distinct_predictor_groups": int(groups.nunique())}
    (work / "passport.json").write_text(json.dumps(passport, indent=2))


def load_features(path):
    return pd.read_csv(path, index_col="id", dtype={field: str for field in VALID_CODES})


def rule(x):
    return x[COMMON].assign(term=(x.term / 12).clip(1, 5)).fillna(3).mean(axis=1).to_numpy()


def models_lr(x):
    categorical = [field for field in x if field in VALID_CODES]
    numerical = [field for field in x if field not in VALID_CODES]
    return make_pipeline(
        ColumnTransformer([
            ("number", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                     StandardScaler()), numerical),
            ("category", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]),
        LogisticRegression(C=1, solver="lbfgs", max_iter=1000),
    )


def development_eda(training, folds, output):
    from scipy.stats import spearmanr

    numeric = COMMON + ["log_amount"]
    data = training.drop(columns="y")
    data[numeric].describe(percentiles=[.01, .05, .5, .95, .99]).T.to_csv(output / "eda_numeric.csv")
    data[numeric].corr(method="spearman").to_csv(output / "eda_spearman.csv")
    categorical_counts = []
    for field in VALID_CODES:
        counts = training.groupby(field)["y"].agg(["size", "sum", "mean"]).reset_index()
        categorical_counts.append(counts.rename(columns={field: "value"}).assign(feature=field))
    pd.concat(categorical_counts, ignore_index=True).to_csv(output / "eda_categories.csv", index=False)
    y = training.y
    outcomes = []
    for fold in sorted(folds.unique()):
        inner = folds.ne(fold)
        valid = ~inner
        for name, fields in SETS.items():
            estimator = models_lr(data[fields][inner])
            predictions = estimator.fit(data[fields][inner], y[inner]).predict_proba(data[fields][valid])[:, 1]
            outcomes.append({"fold": fold, "feature_set": name, "n": int(valid.sum()),
                             "events": int(y[valid].sum()), "auc": roc_auc_score(y[valid], predictions)})
    pd.DataFrame(outcomes).to_csv(output / "eda_development_ablation.csv", index=False)

    profiles, metrics = [], []
    for field in data:
        for fold in sorted(folds.unique()):
            context, valid = folds.ne(fold), folds.eq(fold)
            if field in numeric:
                quantiles = data[field][context].quantile([.2, .4, .6, .8]).dropna().unique()
                bins = pd.cut(data[field], [-np.inf, *sorted(quantiles), np.inf]).astype(str)
            else:
                known = set(data[field][context])
                bins = data[field].where(data[field].isin(known), "(unseen)")
            bins = bins.where(data[field].notna(), "(missing)")
            categories = sorted(set(bins[context]) | {"(unseen)", "(missing)"})
            bins = bins.where(bins.isin(categories), "(unseen)")
            table = pd.crosstab(bins[context], y[context]).reindex(index=categories, columns=[0, 1], fill_value=0)
            prob = (table + .5) / (table.sum() + .5 * len(categories))
            prior_woe = np.log(prob[1] / prob[0])
            valid_table = pd.crosstab(bins[valid], y[valid]).reindex(index=categories, columns=[0, 1], fill_value=0)
            valid_prob = (valid_table + .5) / (valid_table.sum() + .5 * len(categories))
            hold_woe = np.log(valid_prob[1] / valid_prob[0])
            metrics.append({
                "feature": field, "fold": fold, "n": int(valid.sum()), "events": int(y[valid].sum()),
                "auc_fixed_positive_direction": (
                    roc_auc_score(y[valid], data[field][valid].fillna(data[field][context].median()))
                    if field in numeric else np.nan
                ),
                "auc_training_woe": roc_auc_score(y[valid], bins[valid].map(prior_woe)),
                "iv_validation": ((valid_prob[1] - valid_prob[0]) * hold_woe).sum(),
            })
            for category in categories:
                profiles.append({"feature": field, "fold": fold, "bin": category,
                                 "n_fit": int(table.loc[category].sum()),
                                 "bad_fit": int(table.loc[category, 1]),
                                 "woe_fit": prior_woe[category],
                                 "n_valid": int(valid_table.loc[category].sum()),
                                 "bad_valid": int(valid_table.loc[category, 1]),
                                 "woe_valid": hold_woe[category]})
    pd.DataFrame(metrics).to_csv(output / "eda_roc_iv.csv", index=False)
    pd.DataFrame(profiles).to_csv(output / "eda_woe.csv", index=False)

    import matplotlib.pyplot as plt
    import seaborn as sns

    figure, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for field, ax in zip(numeric, axes.flat, strict=True):
        sns.histplot(data=training, x=field, hue="y", discrete=field in COMMON[1:],
                     stat="probability", common_norm=False, ax=ax)
    figure.savefig(output / "eda_distributions.svg")
    plt.close(figure)


def predict(checkpoint, work):
    from tabicl import TabICLClassifier

    if digest(checkpoint) != CHECKPOINT:
        raise ValueError("Unexpected TabICL checkpoint")
    training = load_features(work / "development.csv")
    test = load_features(work / "holdout_inputs.csv")
    y = training.pop("y")
    folds = pd.read_csv(work / "split.csv", index_col="id").loc[training.index, "fold"]
    development_eda(training.join(y), folds, work)
    predictions = [pd.DataFrame({"id": test.index, "budget": 0, "seed": 0,
                                 "feature_set": "common", "model": "rule", "score": rule(test)})]
    histories = []
    for budget in (*BUDGETS, len(training)):
        for seed in (SEEDS if budget in BUDGETS else (0,)):
            ids = np.sort(training.index)
            sample = np.random.default_rng(seed).permutation(ids)[:budget] if seed else ids
            label = y.loc[sample]
            fallback = label.nunique() < 2
            histories.extend({"budget": budget, "seed": seed, "position": j,
                              "id": row, "event_in_history": int(label.loc[row]),
                              "fallback": fallback} for j, row in enumerate(sample, start=1))
            for set_name in ("common", "expanded"):
                fields = SETS[set_name]
                context = training.loc[sample, fields]
                for model in ("lr", "tabicl"):
                    if fallback:
                        scores = rule(test)
                    else:
                        classifier = (models_lr(context) if model == "lr" else TabICLClassifier(
                            model_path=checkpoint, allow_auto_download=False, n_estimators=2,
                            device="cpu", n_jobs=4, random_state=739))
                        scores = classifier.fit(context, label).predict_proba(test[fields])[:, 1]
                    if not np.isfinite(scores).all():
                        raise ValueError("A model produced a non-finite score")
                    predictions.append(pd.DataFrame({
                        "id": test.index, "budget": budget, "seed": seed,
                        "feature_set": set_name, "model": model, "score": scores,
                    }))
    compression = {"method": "gzip", "mtime": 0}
    pd.concat(predictions, ignore_index=True).to_csv(
        work / "predictions.csv.gz", index=False, compression=compression
    )
    pd.DataFrame(histories).to_csv(work / "contexts.csv.gz", index=False, compression=compression)
    packages = ("numpy", "scipy", "pandas", "scikit-learn", "torch", "tabicl", "einops",
                "seaborn", "matplotlib", "plotly")
    environment = {"python": platform.python_version(), "checkpoint_sha256": digest(checkpoint),
                   **{package: importlib.metadata.version(package) for package in packages}}
    (work / "environment.json").write_text(json.dumps(environment, indent=2))


def bootstrap_auc(y, scores, weights):
    order = np.argsort(scores, kind="stable")
    _, starts = np.unique(scores[order], return_index=True)
    ordered_y = y[order]
    negative = np.add.reduceat(weights[:, order] * (1 - ordered_y), starts, axis=1)
    positive = np.add.reduceat(weights[:, order] * ordered_y, starts, axis=1)
    return np.sum(positive * (negative.cumsum(axis=1) - negative / 2), axis=1) / (sum(y) * sum(1 - y))


def frozen_hashes(work):
    return {
        "code": digest(Path(__file__)),
        "protocol": digest(PROTOCOL),
        **{name: digest(work / name) for name in FROZEN_WORK_FILES},
    }


def freeze(work):
    hashes = frozen_hashes(work)
    split = pd.read_csv(work / "split.csv", index_col="id")
    held = split[split.partition.eq("holdout")]
    if not split.index.is_unique or not held.group.is_unique:
        raise ValueError("The row-wise bootstrap requires unique held-out IDs and exact groups")
    if set(held.group) & set(split.loc[split.partition.eq("development"), "group"]):
        raise ValueError("A predictor group crosses the split")
    development = split.loc[split.partition.eq("development")]
    scores = pd.read_csv(work / "predictions.csv.gz")
    keys = ["feature_set", "model", "budget", "seed"]
    grouped = scores.groupby(keys)
    expected = {("common", "rule", 0, 0)}
    expected.update((feature_set, model, budget, seed)
                    for feature_set in ("common", "expanded")
                    for model in ("lr", "tabicl")
                    for budget, seeds in [(n, SEEDS) for n in BUDGETS] + [(len(development), (0,))]
                    for seed in seeds)
    if set(grouped.groups) != expected or not np.isfinite(scores.score).all():
        raise ValueError("Unexpected prediction grid or incomplete finite score coverage")
    for key, frame in grouped:
        if not frame.id.is_unique or set(frame.id) != set(held.index):
            raise ValueError(f"Incomplete paired coverage for {key}")
    contexts = pd.read_csv(work / "contexts.csv.gz")
    histories = contexts.groupby(["budget", "seed"])
    if set(histories.groups) != {(budget, seed) for _, _, budget, seed in expected if budget}:
        raise ValueError("Unexpected context grid")
    for (budget, seed), frame in histories:
        ids = np.sort(development.index)
        sampled = np.random.default_rng(seed).permutation(ids)[:budget] if seed else ids
        ranked = frame.sort_values("position")
        if ranked.position.tolist() != list(range(1, budget + 1)) or not np.array_equal(ranked.id, sampled):
            raise ValueError(f"Unexpected nested training IDs for {budget=} {seed=}")
    hashes["coverage"] = {"finite_fraction": 1.0, "n_ids": len(held), "n_prediction_runs": len(expected)}
    with (work / "freeze.json").open("x", encoding="utf-8") as manifest:
        json.dump(hashes, manifest, indent=2)
        manifest.write("\n")


def evaluate(work, output):
    import plotly.express as px
    import shutil

    saved_hashes = json.loads((work / "freeze.json").read_text(encoding="utf-8"))
    coverage = saved_hashes.pop("coverage")
    if saved_hashes != frozen_hashes(work):
        raise ValueError("Files changed after holdout freeze")
    split = pd.read_csv(work / "split.csv", index_col="id")
    held = split[split.partition.eq("holdout")]
    if not held.group.is_unique:
        raise ValueError("Repeated exact groups in the holdout would require a group bootstrap")
    outcomes = pd.read_csv(work / "holdout_outcomes.csv", index_col="id").sort_index()
    if not outcomes.index.equals(held.sort_index().index):
        raise ValueError("Holdout outcomes do not match the split")
    scores = pd.read_csv(work / "predictions.csv.gz")
    y = outcomes.y.to_numpy()
    rng = np.random.default_rng(31979)
    n_bootstrap = 2000
    weights = np.zeros((n_bootstrap, len(y)), dtype=int)
    for label in (0, 1):
        subset = np.flatnonzero(y == label)
        weights[:, subset] = rng.multinomial(len(subset), np.full(len(subset), 1 / len(subset)), size=n_bootstrap)
    seed_draws = rng.integers(0, len(SEEDS), size=(n_bootstrap, len(SEEDS)))

    results, boot = [], {}
    keys = ["feature_set", "model", "budget", "seed"]
    for key, frame in scores.groupby(keys):
        result = frame.set_index("id").score.sort_index()
        if not result.index.equals(outcomes.index):
            raise ValueError(f"Score alignment failed for {key}")
        values = result.to_numpy()
        results.append(dict(zip(keys, key, strict=True), auc=roc_auc_score(y, values),
                            ap=average_precision_score(y, values), n=len(y), events=int(y.sum())))
        boot[key] = bootstrap_auc(y, values, weights)
    run_metrics = pd.DataFrame(results)
    run_metrics.to_csv(output / "metrics_by_seed.csv", index=False)

    curve, boot_mean = [], {}
    for key, frame in run_metrics.groupby(keys[:3]):
        replicates = np.array([boot[(*key, seed)] for seed in frame.seed])
        draws = replicates[0] if len(replicates) == 1 else replicates.T[
            np.arange(n_bootstrap)[:, None], seed_draws].mean(axis=1)
        boot_mean[key] = draws
        curve.append(dict(zip(keys[:3], key, strict=True), auc=frame.auc.mean(),
                          lo=np.quantile(draws, .025), hi=np.quantile(draws, .975),
                          ap=frame.ap.mean(), sd_across_seeds=frame.auc.std(),
                          n_seeds=len(frame), n=len(y), events=int(y.sum())))
    summary = pd.DataFrame(curve)
    contexts = pd.read_csv(work / "contexts.csv.gz")
    failed = contexts.groupby(["budget", "seed"]).fallback.first().groupby("budget").mean()
    summary["run_fallback_fraction"] = summary.budget.map(failed).fillna(0)
    summary["finite_score_coverage"] = coverage["finite_fraction"]
    summary.to_csv(output / "curve.csv", index=False)
    points = summary.set_index(keys[:3]).auc
    comparisons = []
    simple_rule = ("common", "rule", 0)
    for feature_set in ("common", "expanded"):
        for budget in sorted(failed.index):
            lr = (feature_set, "lr", budget)
            fm = (feature_set, "tabicl", budget)
            for left, right in ((fm, lr), (fm, simple_rule), (lr, simple_rule)):
                delta = boot_mean[left] - boot_mean[right]
                comparisons.append({"feature_set": feature_set, "budget": budget,
                                    "comparison": f"{left[1]} - {right[1]}",
                                    "delta_auc": points[left] - points[right],
                                    "lo": np.quantile(delta, .025), "hi": np.quantile(delta, .975)})
    pd.DataFrame(comparisons).to_csv(output / "paired_deltas.csv", index=False)

    chart_data = summary[summary.feature_set.eq("common")].sort_values("budget")
    figure = px.line(chart_data[chart_data.model.ne("rule")], x="budget", y="auc", color="model",
                     markers=True, labels={"budget": "Размеченные кредиты", "auc": "ROC-AUC"})
    reference = chart_data[chart_data.model.eq("rule")].iloc[0]
    figure.add_hrect(y0=reference.lo, y1=reference.hi, opacity=.12, fillcolor="gray", line_width=0)
    figure.add_hline(y=reference.auc, line_dash="dash", annotation_text="Правило, 0 меток")
    for trace in figure.data:
        subset = chart_data[chart_data.model.eq(trace.name)]
        trace.error_y = {"type": "data", "symmetric": False, "array": subset.hi - subset.auc,
                         "arrayminus": subset.auc - subset.lo}
    figure.write_html(output / "learning_curves.html", include_plotlyjs=True)
    for pattern in ("eda_*", "*.json", "split.csv", "contexts.csv.gz", "predictions.csv.gz",
                    "holdout_outcomes.csv"):
        for file in work.glob(pattern):
            shutil.copy(file, output / file.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "predict", "freeze", "evaluate"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("public/cold-start/external"))
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    if args.phase == "prepare":
        prepare(args.archive, args.work)
    elif args.phase == "predict":
        predict(args.checkpoint, args.work)
    elif args.phase == "freeze":
        freeze(args.work)
    else:
        args.output.mkdir(exist_ok=True, parents=True)
        evaluate(args.work, args.output)


if __name__ == "__main__":
    main()
