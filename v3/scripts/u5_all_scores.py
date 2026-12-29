"""Unplanned follow-up U5, fifth part: the summary "all eleven scores" on the 89 base models, reported scale.

oof_linear_U5.csv.gz holds this summary for the transformed scales on both grids and oof_linear_V1/V9 hold it for the
96 configurations. This script adds the missing cells, the 89 base models on the reported scale with and without date
adjustment, under ridge and the folds of the main analysis. Output: oof_linear_U5b.csv.gz.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, pandas as pd
import v3core as vc
from v3paths import RESULTS as OUT
if __name__ == "__main__":
    df = vc.load(); parts = []
    for g, scales in (("G89", ("raw", "dateadj")), ("G96", ("dateadj",))):
        G = vc.grid(df, g)
        for sc in scales:
            o, _ = vc.run_lobo(G, vc.PRIMARY, "eleven", ["mean", "raw"], ["ridge"], scale=sc)
            for c, v in (("grid", g), ("pool", "eleven"), ("scale", sc), ("scheme", "random"), ("repetition", 0), ("item", "U5b")):
                if c in o: o[c] = v
                else: o.insert(0, c, v)
            parts.append(o)
    O = pd.concat(parts, ignore_index=True); O.to_csv(f"{OUT}/oof_linear_U5b.csv.gz", index=False)
    O["se"] = (O.y_std - O.y_pred) ** 2
    print(O[O.target.isin(vc.ECON5)].groupby(["grid", "scale", "representation"]).se.mean().round(4).to_string())
