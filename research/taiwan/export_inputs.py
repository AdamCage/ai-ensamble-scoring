"""Materialize the admitted feature matrix and the two prompt formats without outcomes."""
import json

import pandas as pd

from research.llm import EXTERNAL_VARIANTS
from . import llm, remote
from .features import build_features, raw_view, RAW_COLUMNS
from .median_ratios import median_ratios
from .prepare import DATA, OUT


def export():
    parts = []
    for split, name in (("dev","dev.csv"),("holdout","holdout_x.csv"),("external","external_x.csv")):
        x = pd.read_csv(DATA/name,usecols=["id","group","fold",*RAW_COLUMNS])
        parts.append(pd.concat([x[["id","group","fold"]].assign(split=split),raw_view(x),build_features(x)],axis=1))
    matrix = pd.concat(parts,ignore_index=True)
    if not matrix.id.is_unique or "y" in matrix or len(matrix.columns)!=84:
        raise ValueError("Invalid feature export")
    matrix.to_parquet(DATA/"feature_matrix.parquet",index=False)
    ratios = median_ratios(matrix)
    pd.concat([matrix[["id","group","fold","split"]],ratios],axis=1).to_parquet(DATA/"median_ratios.parquet",index=False)
    by_id = matrix.join(ratios).loc[matrix.split.eq("dev")].sort_values("id")
    bill = "bill_ratio_to_prior3_median_sep"
    examples = []
    for kind, candidates in (("positive reference",by_id[by_id[bill].between(.1,2)]),
                             ("unavailable reference",by_id[by_id[bill].isna()])):
        account = candidates.iloc[0]
        examples.append({"example":kind,"id":account.id,"september_bill":account.BILL_AMT1,
                         "august_bill":account.BILL_AMT2,"july_bill":account.BILL_AMT3,"june_bill":account.BILL_AMT4,
                         "prior_median":account[["BILL_AMT2","BILL_AMT3","BILL_AMT4"]].median(),"ratio":account[bill]})
    pd.DataFrame(examples).to_csv(OUT/"features/median_ratio_examples.csv",index=False)
    # Empty values are placeholders showing exact keys; actual contents regenerate using the matrix and ID.
    example = {"id":"template","fields":dict.fromkeys(llm.FIELDS),"expert":0.5}
    for folder, variants, render in ((OUT/"llm",llm.VARIANTS,llm.render),
                                     (OUT/"routerai",EXTERNAL_VARIANTS,remote.build)):
        catalog = {variant:render(example,variant)[0] for variant in variants}
        (folder/"prompt_templates.json").write_text(json.dumps(catalog,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    export()
