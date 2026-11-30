"""Class-conditioned SHAP plots after the final outcomes are released."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from research.taiwan.features import FEATURE_GROUPS

OUT = Path("results/taiwan/ml")
RELEASED_OUTCOMES = Path("data/taiwan/sealed/holdout_y.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outcomes", type=Path, help="Released CSV with id,y")
    args = parser.parse_args()
    if args.outcomes.resolve() != RELEASED_OUTCOMES.resolve():
        parser.error(f"Expected registered holdout outcomes at {RELEASED_OUTCOMES}")
    from research.taiwan.seal import verify

    verify(require_release=True)
    saved = np.load(OUT / "shap_holdout.npz")
    labels = pd.read_csv(args.outcomes, dtype={"id": str}).set_index("id", verify_integrity=True)
    ids = saved["ids"]
    y = labels.loc[ids, "y"].to_numpy()
    scores = saved["base"] + saved["values"].sum(axis=1)
    assert np.allclose(saved["base"], saved["base"][0])
    assert set(y) == {0, 1}
    base = float(saved["base"][0])
    values = saved["values"]
    data = saved["feature_values"]
    names = saved["feature_names"].tolist()
    order = np.argsort(-np.abs(values).mean(axis=0), kind="stable")
    selected = {}
    decision_paths = [np.array([base])]
    for label in (0, 1):
        pool = np.flatnonzero(y == label)
        typical = pool[np.lexsort((ids[pool], np.abs(scores[pool] - np.median(scores[pool]))))]
        adverse = pool[np.lexsort((ids[pool], scores[pool] * (1 if label else -1)))]
        chosen = []
        roles = []
        for role, indices in (("adverse_rank", adverse), ("near_class_median", typical)):
            for idx in [idx for idx in indices if idx not in chosen][:24]:
                chosen.append(idx)
                roles.append(role)
        selected[label] = (pool, np.array(chosen), roles)
        decision_paths.append(base + np.cumsum(values[chosen][:, order[::-1]], axis=1).ravel())

    uses = pd.DataFrame()
    flow = np.concatenate(decision_paths)
    margin = max(0.01, np.ptp(flow) * 0.05)
    shared_decision_range = (float(flow.min() - margin), float(flow.max() + margin))
    limit = float(np.abs(values).max() * 1.04)
    # Pooled within-feature percentiles keep color meaning consistent across classes.
    color_data = pd.DataFrame(data).rank(pct=True).to_numpy()
    summary = {}
    for label, (pool, chosen, roles) in selected.items():
        np.random.seed(20261130)
        explanation = shap.Explanation(values=values[pool], data=color_data[pool],
                                       feature_names=names, base_values=saved["base"][pool])
        axis = shap.plots.beeswarm(explanation, order=order, max_display=len(names),
                                  show=False, color_bar_label="Pooled feature percentile")
        for collection in axis.collections:
            collection.set_clim(0, 1)
        axis.set_xlim(-limit, limit)
        axis.set_xlabel("Contribution to positive-class raw margin")
        axis.set_title(f"Actual y={label} (n={len(pool):,})")
        axis.figure.savefig(OUT / f"shap_beeswarm_y{label}.svg", bbox_inches="tight")
        plt.close(axis.figure)

        shap.decision_plot(base, values[chosen], feature_names=names, feature_order=order[::-1],
                           xlim=shared_decision_range, feature_display_range=slice(None, None, -1),
                           show=False, auto_size_plot=True)
        axis = plt.gca()
        axis.set_xlabel("Positive-class raw margin")
        axis.set_title(f"Actual y={label} ({len(chosen):,} of {len(pool):,})")
        axis.figure.savefig(OUT / f"shap_decision_y{label}.svg", bbox_inches="tight")
        plt.close(axis.figure)
        uses = pd.concat([uses, pd.DataFrame({"id": ids[chosen], "y": label, "role": roles,
                                             "raw_margin": scores[chosen]})], ignore_index=True)
        summary[label] = {"n_class": len(pool), "n_plotted": len(chosen),
                          "coverage": float(len(chosen) / len(pool))}
    uses.to_csv(OUT / "shap_decision_ids.csv", index=False)
    stats = pd.DataFrame({"feature": names})
    for label in (0, 1):
        contributions = values[y == label]
        stats[f"mean_abs_y{label}"] = np.abs(contributions).mean(axis=0)
        stats[f"mean_signed_y{label}"] = contributions.mean(axis=0)
    stats.iloc[order].to_csv(OUT / "shap_group_contributions.csv", index=False)
    membership = {name: group for group, members in FEATURE_GROUPS.items() for name in members}
    feature_group = np.array([membership.get(name, "raw") for name in names])
    groups = []
    for label in (0, 1):
        for group in dict.fromkeys(feature_group):
            part = values[y == label][:, feature_group == group]
            groups.append({"y": label, "group": group, "features": part.shape[1],
                           "mean_abs_net": np.abs(part.sum(axis=1)).mean(),
                           "mean_sum_abs": np.abs(part).sum(axis=1).mean(),
                           "mean_signed_net": part.sum(axis=1).mean()})
    pd.DataFrame(groups).to_csv(OUT / "shap_feature_blocks.csv", index=False)
    top = order[:20]
    top_names = [names[i] for i in top]
    pd.DataFrame(data[:, top], columns=top_names).corr(method="spearman").to_csv(
        OUT / "shap_top_feature_spearman.csv")
    (OUT / "shap_plot_metadata.json").write_text(json.dumps({
        "reference": "LightGBM training-path-dependent TreeSHAP reference",
        "base": base, "scale": "positive-class raw margin", "feature_order": [names[i] for i in order],
        "decision_select": "Up to 24 worst-ranked, then up to 24 remaining nearest class median, ties by ID",
        "groups": summary, "beeswarm_x": [-limit, limit], "decision_x": shared_decision_range,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()



