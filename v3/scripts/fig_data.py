"""Tidy inputs for the paper's data figures, read from the round's result tables. No value is typed by hand."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import sys, pandas as pd
import make_tables_scale as mts
from v3paths import RESULTS as OUT; rows = []
for how in mts.HOWS:
    for scale in ("raw", "dateadj"):
        for con in ("mean->f1", "f1->k3", "mean->k3", "f1->raw"):
            for ts in ("economic4", "nonecon8"):
                v = mts.bb("G96", mts.sckey(how, scale), con, ts)
                if v is not None:
                    rows.append(dict(transform=how, scale=scale, contrast=con, target_set=ts, dmse=v[0], ci_lo=v[1], ci_hi=v[2]))
F = pd.DataFrame(rows); F.to_csv(f"{OUT}/fig4_predict_by_scale.csv", index=False); print(F.round(4).to_string(index=False))
