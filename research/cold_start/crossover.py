"""Grid-specific local vs fixed-FM contrasts with shared test bootstrap draws."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.cold_start.learning import OUT, OUTCOMES, PREDICTIONS, SIZES
from research.cold_start.learning_eval import BOOTSTRAP_SEED, DRAWS, weighted_metrics


def main():
    scored = pd.read_csv(PREDICTIONS)
    labels = pd.read_csv(OUTCOMES, index_col="id")
    if not labels.group.is_unique:
        raise ValueError("Bootstrap requires one group per row")
    y = labels.y.to_numpy()
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    w = np.vstack([np.ones(len(y)), rng.multinomial(len(y), np.full(len(y), 1/len(y)), size=DRAWS)])
    prior = scored.query("n==0 and model=='foundation'").set_index("id").loc[labels.index, "p"]
    ref = weighted_metrics(y, prior.to_numpy(), w)[:, 0]
    rows = []
    for model in ["logistic","lightgbm"]:
        results = []
        for n in SIZES[1:]:
            table = scored[scored.n.eq(n) & scored.model.eq(model)].pivot(index="id", columns="seed", values="p")
            if set(table.index) != set(labels.index) or table.isna().any().any():
                raise ValueError("Unpaired grid")
            vals = [weighted_metrics(y, p.to_numpy(), w)[:, 0] for _, p in table.loc[labels.index].items()]
            results.append(np.mean(vals,axis=0)-ref)
        a = np.stack(results)
        # One simultaneous two-sided band for the six sizes of each algorithm.
        width = np.quantile(np.max(np.abs(a[:,1:] - a[:,0,None]), axis=0), .95)
        for n, diffs in zip(SIZES[1:], results, strict=True):
            lo, hi = np.quantile(diffs[1:], [.025,.975])
            rows.append([model,n,diffs[0],lo,hi,diffs[0]-width,diffs[0]+width])
    pd.DataFrame(rows, columns=["model","n","delta_auc_vs_fm","point_lo","point_hi","band_lo","band_hi"]).to_csv(
        OUT / "crossover.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
