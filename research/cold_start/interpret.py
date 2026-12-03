"""Reconstruct the fitted n=1000 Taiwan boosters and verify additive explanations."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import logit, expit

from research.cold_start.learning import CAL, EPS, OUT, OUTCOMES, PARAMS, PREDICTIONS, ROUNDS, cohort
from research.taiwan.ml_train import views
from research.taiwan.shap_atlas import Atlas, plot_summaries
from research.taiwan_fresh.controls import full_view


def main():
    table = cohort()
    design = full_view(views(table)[0], table)
    hist = table.index[table.split.eq("calibration")]
    test = table.index[table.split.eq("test")]
    labels = pd.read_csv(CAL, index_col="id").loc[hist, "y"]
    outcomes = pd.read_csv(OUTCOMES, index_col="id").loc[test, "y"].to_numpy()
    scores = pd.read_csv(PREDICTIONS).query("n==1000").pivot(index="id", columns="model", values="p").loc[test]
    coeff = pd.read_csv(OUT / "coefficients.csv").query("n==1000 and model=='platt'").iloc[0]
    calibrated = coeff.intercept + coeff.slope * logit(table.foundation.clip(EPS, 1-EPS))
    params = PARAMS | {"min_data_in_leaf": max(4, round(len(hist)*.04))}
    for model, use_prior in [("lightgbm", False), ("prior_boost", True)]:
        atlas = Atlas(OUT / "interpretation" / model)
        train = lgb.Dataset(design.loc[hist], label=labels, init_score=calibrated.loc[hist] if use_prior else None)
        booster = lgb.train(params, train, num_boost_round=ROUNDS)
        contrib = booster.predict(design.loc[test], pred_contrib=True, num_threads=2)
        values, base = contrib[:, :-1], contrib[0, -1]
        np.testing.assert_allclose(contrib[:, -1], base, rtol=0, atol=1e-12)
        names = list(design.columns)
        features = design.loc[test].to_numpy()
        if use_prior:
            # A known additive offset, shown separately from TreeSHAP of the residual model.
            mean = calibrated.loc[hist].mean()
            values = np.column_stack([values, calibrated.loc[test] - mean])
            base += mean
            names.append("FM calibrated logit (offset)")
            features = np.column_stack([features, table.loc[test, "foundation"]])
        margins = base + values.sum(axis=1)
        error = float(np.max(np.abs(expit(margins).clip(EPS, 1-EPS) - scores[model])))
        if error > 1e-10:
            raise ValueError(f"Failed to reconstruct {model} from its additive contributions: {error}")
        order = np.argsort(-np.abs(values).mean(axis=0), kind="stable")
        np.savez_compressed(atlas.path / "contributions.npz", id=np.asarray(test, dtype=str), y=outcomes,
                            contributions=values, features=features, names=np.asarray(names, dtype=str),
                            base=base, margin=margins, feature_order=order)
        profile = plot_summaries(atlas, test, outcomes, base, margins, values, features, names, order)
        pd.DataFrame({"feature":np.array(names)[order],"mean_abs_contribution":np.abs(values).mean(axis=0)[order]}
                     ).to_csv(atlas.path / "importance.csv", index=False)
        (atlas.path / "checks.json").write_text(json.dumps({"model":model, "n":len(test),
             "events":int(outcomes.sum()), "max_probability_reconstruction_error":error, **profile},
             indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
