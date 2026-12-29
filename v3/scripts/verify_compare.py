"""Set the values of the second implementation beside the values of this round.

The second implementation (folder verify/, written from the frozen plan without access to the scripts of this round
or their outputs) saved its values to VERIFY_RESULTS.csv. This script looks up the same quantity in the result tables
of this round and writes verify_compare.csv with both values and their absolute difference. Bootstrap limits are
compared with the B = 2,000 limits of the round's own tables, because the second implementation used B = 2,000.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os, shutil, numpy as np, pandas as pd

from v3paths import RESULTS as OUT
VER = f"{OUT}/verify"
MX = {"G96 raw": "G96_raw", "G96 date-adjusted": "G96_dateadj", "G89 raw": "G89_raw", "G89 date-adjusted": "G89_dateadj"}


def main():
    V = pd.read_csv(f"{VER}/VERIFY_RESULTS.csv")
    A = pd.read_csv(f"{OUT}/archived_checks.csv").set_index(["quantity", "grid"]).value
    EG = pd.read_csv(f"{OUT}/v2_eigen_pa.csv").set_index(["matrix", "factor"]); RU = pd.read_csv(f"{OUT}/v2_rules.csv")
    KM = pd.read_csv(f"{OUT}/v2_k_models.csv").set_index(["matrix", "k"]); MS = pd.read_csv(f"{OUT}/v2_k_models_multistart.csv").set_index(["matrix", "k"])
    BS = pd.read_csv(f"{OUT}/v2_bound_sensitivity.csv").set_index(["matrix", "bound"]).share_k3
    C = pd.read_csv(f"{OUT}/v1_contrasts_linear.csv"); C = C[C.learner == "ridge"]
    M = pd.read_csv(f"{OUT}/v1_metrics.csv"); M = M[(M.learner == "ridge") & (M.grid == "G96")]
    BT = pd.read_csv(f"{OUT}/v7_block_test.csv"); BT = BT[(BT.residual == "factor") & (BT.block_size == 4)].set_index("matrix")
    import v3core as vc
    U1 = pd.read_csv(f"{OUT}/u1_f1_to_richer.csv") if os.path.exists(f"{OUT}/u1_f1_to_richer.csv") else None
    def dm(grid, con, ts, t="pooled"):
        r = C[(C.grid == grid) & (C.contrast == con) & (C.target_set == ts) & (C.target == t)]
        return r.iloc[0] if len(r) else None
    rows = []
    for r in V.itertuples():
        ours = np.nan; kind = "point"; q = r.quantity
        if r.item == "A":
            ours = A[({"rows": "n_rows", "base models": "n_base_models", "developers": "n_developers"}[q], r.where)]; kind = "count"
        elif r.item == "B":
            m = MX[r.where]
            if q == "retained":
                ours = float(RU[(RU.matrix == m) & (RU.rule == "parallel_analysis")].k.iloc[0]); kind = "count"
            else:
                what, f = q.split(" "); ours = EG.loc[(m, int(f)), "eigenvalue" if what == "eigenvalue" else "pa_threshold"]
        elif r.item == "C":
            m = MX[r.where]
            if q.startswith("k min BIC"):
                if "alt psi" in q:
                    kind = "skip"
                else:
                    ours = float(KM.xs(m, level="matrix").BIC.idxmin()); kind = "count"
                name = None
            else:
                name, k = q.rsplit(" k=", 1); k = int(k)
            if name is None:
                pass
            elif "alt psi" in name:
                kind = "skip"
            else:
                ours = KM.loc[(m, k), {"F": "F", "chi2": "chi2", "df": "df", "BIC": "BIC"}[name]]; kind = "count" if name == "df" else "point"
        elif r.item == "D":
            m = MX[r.where]
            ours = {"share, library fit": KM.loc[(m, 3), "first_factor_share"], "F, library fit": KM.loc[(m, 3), "F"],
                    "share, lowest F found": MS.loc[(m, 3), "first_factor_share_best"], "lowest F found": MS.loc[(m, 3), "F_best"]}[q]
        elif r.item == "D context":
            m = MX[r.where]; b = float(q.replace("share at lower bound ", "")); ours = BS[(m, b)] if (m, b) in BS.index else np.nan
        elif r.item in ("E", "I"):
            body = q.replace("dMSE(", ""); con, rest = body.split(") ")
            if rest in ("economic four", "other eight"):
                x = dm(r.where, con, "economic4" if rest == "economic four" else "nonecon8")
            else:
                x = dm(r.where, con, "single", rest)
            ours = x.dmse if x is not None else np.nan
        elif r.item == "F":
            con, unit, side = q.split(" "); x = dm(r.where, con, "economic4"); kind = "limit"
            ours = x[f"ci_{'lo' if side == 'lower' else 'hi'}_{unit}"]
        elif r.item == "G":
            ts, rep = q.replace("mean R2 ", "").split(", "); members = vc.ECON4 if ts == "economic four" else vc.NONECON8
            ours = M[(M.representation == rep) & M.target.isin(members)].test_r2.mean()
        elif r.item == "H":
            m = MX[r.where]; ours = BT.loc[m, {"T(economic)": "T_economic", "rank": "rank", "share at or above": "share_at_or_above"}[q]]
            kind = "count" if q == "rank" else "point"
        if kind != "skip":
            rows.append(dict(item=r.item, where=r.where, quantity=q, second_implementation=r.value, this_round=float(ours) if ours is not None else np.nan,
                             abs_difference=abs(r.value - float(ours)) if ours is not None and not pd.isna(ours) else np.nan, kind=kind))
    R = pd.DataFrame(rows); R.to_csv(f"{OUT}/verify_compare.csv", index=False)
    os.makedirs(f"{OUT}/verify", exist_ok=True)
    for f in os.listdir(VER):
        if f.endswith((".py", ".md", ".csv", ".json")):
            pass          # the files already lie in results/verify
    S = R.dropna(subset=["abs_difference"])
    return R, {k: (len(g), float(g.abs_difference.max())) for k, g in S.groupby("kind")}, int(R.abs_difference.isna().sum())


if __name__ == "__main__":
    R, s, miss = main(); print(len(R), s, "unmatched", miss)
