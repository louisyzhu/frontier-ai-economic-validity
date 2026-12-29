"""V3 (intervals at three resampling units) and V4 (who is in the sample)."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import sys, time, numpy as np, pandas as pd
from numpy.random import default_rng
import v3core as vc

from v3paths import RESULTS as OUT


def share_first(X, fast=True):
    """Cell 23 statistic: share of the first unrotated ML factor in a three-factor extraction."""
    if fast:
        L = vc.ml_fast(np.corrcoef(X, rowvar=False), 3)[0]
    else:
        L = vc.fa_fit(X, 3, None).loadings_
    ssl = (L ** 2).sum(0)
    return float(ssl[0] / ssl.sum())


def drop_bootstrap(G, B=2000):
    """H2(ii) drop of cell 60, resampling configurations, base models and developers."""
    Z = vc.zmat(G[vc.PRIMARY].values); days = G["days"].values; n = len(G)
    def drop(idx):
        Zi = Z[idx]
        return (share_first(Zi) - share_first(vc.date_adjust(Zi, days[idx]))) * 100
    point = drop(np.arange(n))
    rows = []
    for unit, labels in (("configuration", None), ("base_model", G["base"].values), ("developer", G["developer"].values)):
        rng = default_rng(42)
        if labels is None:
            draws = [rng.integers(0, n, n) for _ in range(B)]
        else:
            labs, inv = np.unique(labels.astype(str), return_inverse=True)
            members = [np.flatnonzero(inv == g) for g in range(len(labs))]
            draws = [np.concatenate([members[g] for g in rng.integers(0, len(labs), len(labs))]) for _ in range(B)]
        bs = np.array([drop(ix) for ix in draws])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append(dict(unit=unit, point=point, ci_lo=lo, ci_hi=hi, p_drop_ge_15=float((bs >= 15).mean()),
                         n_groups=n if labels is None else len(set(labels))))
    return pd.DataFrame(rows)


def v3_main():
    t0 = time.time(); df = vc.load()
    C = pd.read_csv(f"{OUT}/v1_contrasts_linear.csv")
    keep = C[(C.contrast == "mean->k3") & (C.learner == "ridge") & (C.grid.isin(["G96", "G89"]))].copy()
    keep.insert(0, "part", "dmse_mean_to_k3_ridge")
    keep.to_csv(f"{OUT}/v3_dmse_intervals.csv", index=False)
    drops = []
    for g in ("G96", "G89"):
        G = vc.grid(df, g)
        Z = vc.zmat(G[vc.PRIMARY].values)
        chk = (share_first(Z), share_first(Z, fast=False), share_first(vc.date_adjust(Z, G["days"].values)),
               share_first(vc.date_adjust(Z, G["days"].values), fast=False))
        print(f"{g}: first-factor share raw {chk[0]*100:.2f} (factor_analyzer {chk[1]*100:.2f}), "
              f"date-adjusted {chk[2]*100:.2f} (factor_analyzer {chk[3]*100:.2f})", flush=True)
        d = drop_bootstrap(G); d.insert(0, "grid", g); drops.append(d)
        print(f"[{time.time()-t0:4.0f}s] drop bootstrap {g} done", flush=True)
    D = pd.concat(drops); D.to_csv(f"{OUT}/v3_h2_drop.csv", index=False)
    # leave-one-developer-out jackknife of the pooled economic contrast, no refit
    oof = pd.read_csv(f"{OUT}/oof_linear_V1.csv.gz")
    o = oof[(oof.grid == "G96") & (oof.learner == "ridge") & (oof.target.isin(vc.ECON4))]
    G96 = vc.grid(df, "G96")
    Dm = vc.sq_err_matrix(o, "mean", "ridge", vc.ECON4, 96) - vc.sq_err_matrix(o, "k3", "ridge", vc.ECON4, 96)
    dev = G96["developer"].values
    J = pd.DataFrame([dict(dropped=d, n_rows_dropped=int((dev == d).sum()), dmse=float(Dm[:, dev != d].mean()))
                      for d in sorted(set(dev))])
    J.to_csv(f"{OUT}/v3_jackknife_developer.csv", index=False)
    return keep, D, J


def v4_main():
    df = vc.load()
    in96 = df[vc.PRIMARY].notna().all(axis=1)
    rows = []
    def add(q, a, b, extra=""):
        rows.append(dict(quantity=q, in_96=a, outside_325=b, note=extra))
    for name, mask in (("n", None),):
        add("n", int(in96.sum()), int((~in96).sum()))
    rd = df["releaseDate"]
    for lab, fn in (("release_median", lambda s: s.median()), ("release_q1", lambda s: s.quantile(0.25)), ("release_q3", lambda s: s.quantile(0.75))):
        add(lab, str(fn(rd[in96]).date()), str(fn(rd[~in96]).date()))
    add("developers", int(df.developer[in96].nunique()), int(df.developer[~in96].nunique()))
    add("share_reasoning", float(df.isReasoning[in96].astype(float).mean()), float(df.isReasoning[~in96].astype(float).mean()))
    add("share_open_weights", float(df.isOpenWeights[in96].astype(float).mean()), float(df.isOpenWeights[~in96].astype(float).mean()))
    add("share_parameter_count_known", float(df.totalParameters[in96].notna().mean()), float(df.totalParameters[~in96].notna().mean()))
    for c in vc.DENSE9:
        z = (df[c] - df[c].mean()) / df[c].std(ddof=0)
        a, b = z[in96].dropna(), z[~in96].dropna()
        sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        add(f"mean_z_{c}", float(a.mean()), float(b.mean()), f"n {len(a)} vs {len(b)}; SMD {float((a.mean() - b.mean()) / sp):+.3f}")
    cov = df[vc.PRIMARY].notna().sum()
    for c in vc.PRIMARY:
        add(f"coverage_{c}", int(df.loc[in96, c].notna().sum()), int(df.loc[~in96, c].notna().sum()), f"total {int(cov[c])} of 421")
    top = df.developer.value_counts().index[:8]
    for d in top:
        add(f"developer_share_{d}", float((df.developer[in96] == d).mean()), float((df.developer[~in96] == d).mean()))
    S = pd.DataFrame(rows); S.to_csv(f"{OUT}/v4_sample.csv", index=False)
    sparse = ["gdpval_elo", "terminalbenchV21", "tauBanking"]
    in103 = df[sparse].notna().all(axis=1)
    seven = df[in103 & ~in96][["name", "developer", "releaseDate"] + vc.PRIMARY].copy()
    seven["lacks"] = seven[vc.PRIMARY].isna().apply(lambda r: ",".join([c for c in vc.PRIMARY if r[c]]), axis=1)
    seven = seven[["name", "developer", "releaseDate", "lacks"]]
    seven.to_csv(f"{OUT}/v4_in103_not96.csv", index=False)
    return S, seven, int(in103.sum())


if __name__ == "__main__":
    v3_main(); v4_main()
