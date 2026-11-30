"""Plot the measured history effect and Optuna convergence on development only."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

OUT = Path("results/taiwan/ml")


def main():
    fits = pd.read_csv(OUT / "fold_fits.csv")
    history = fits.loc[fits.model.str.startswith("boosting_history_") | fits.model.eq("boosting_full_fixed")].copy()
    history = history.sort_values(["fraction", "fold"])
    history.to_csv(OUT / "history_curve_folds.csv", index=False)
    summary = history.groupby("fraction", as_index=False).agg(
        mean_auc=("auc", "mean"), fold_sd_auc=("auc", "std"),
        mean_n_train=("n_train", "mean"), mean_events_train=("events_train", "mean"),
    )
    summary.to_csv(OUT / "history_curve.csv", index=False)
    sns.set_theme(style="whitegrid")
    fig, axis = plt.subplots(figsize=(7, 4))
    sns.lineplot(data=history, x="fraction", y="auc", units="fold", estimator=None,
                 color="#9fa9b8", alpha=.55, ax=axis)
    sns.lineplot(data=summary, x="fraction", y="mean_auc", label="Mean across folds",
                 marker="o", color="#174b80", ax=axis)
    axis.set(xscale="log", xlabel="Fraction of development training groups", ylabel="ROC-AUC")
    axis.set_xticks(summary.fraction, labels=[f"{x:.0%}" for x in summary.fraction])
    fig.tight_layout()
    fig.savefig(OUT / "history_curve.svg")
    plt.close(fig)

    trials = pd.concat([pd.read_csv(path).assign(study=path.stem.split("_")[-1])
                        for path in sorted(OUT.glob("optuna_2026*.csv"))], ignore_index=True)
    completed = trials.loc[trials.state.eq("COMPLETE")].copy()
    completed["best_so_far"] = completed.groupby("study")["value"].cummax()
    fig, axis = plt.subplots(figsize=(7, 4))
    sns.scatterplot(data=completed, x="number", y="value", hue="study", ax=axis)
    sns.lineplot(data=completed, x="number", y="best_so_far", hue="study", legend=False, ax=axis)
    axis.set(xlabel="Trial number", ylabel="Mean fold ROC-AUC")
    fig.tight_layout()
    fig.savefig(OUT / "optuna_curve.svg")
    plt.close(fig)

    logit = pd.read_csv(OUT / "logit_matrix.csv")
    matrix = logit.pivot(index="encoding", columns="scaler", values="mean_fold_auc")
    matrix = matrix.reindex(index=["numeric", "oe", "ohe"],
                            columns=["identity", "robust", "yeo_johnson", "quantile", "standard", "minmax"])
    fig, axis = plt.subplots(figsize=(8, 3.2))
    sns.heatmap(matrix, annot=True, fmt=".4f", cmap="crest", ax=axis, cbar_kws={"label": "Mean fold ROC-AUC"})
    axis.set(xlabel="Transformation", ylabel="PAY encoding")
    fig.tight_layout()
    fig.savefig(OUT / "logit_matrix.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()

