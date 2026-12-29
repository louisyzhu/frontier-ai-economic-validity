"""Unplanned follow-up U16. The unit of the plan, one row per base model, with two faults of the archived code repaired.

A critical reading found two faults in the base-model rows that the first analysis built and this round took over.
1. The archived key strips "(high)" or "(Reasoning)" from a name and leaves "(xhigh)", "(max)", "(Non-Reasoning)" and
   "(Adaptive Reasoning, Max Effort)" in it, so that GPT-5.5 (xhigh) counts as a base model of its own.
2. The archived rows come from groupby().first(), which takes the first value of every column that is not missing. Where
   the best configuration of a base model lacks a score, the row borrows it from another configuration.
This script counts both, rebuilds the plan's unit as one row per base model, the configuration with the highest index of
the operator, with nothing borrowed and with every effort setting read as a setting, and applies the plan's rules to it.
It also repeats the intervals over base models and the folds grouped by base model on the 96 configurations with the
corrected key.
Output: u16_rows.csv (what each set of rows holds), u16_plan.csv (the plan's rules by set of rows), u16_intervals.csv.
"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import re, sys, numpy as np, pandas as pd
from numpy.random import default_rng
import v3core as vc, v7_v11
from v3_v4 import share_first, drop_bootstrap
from u12_parabola_scales import rescale
from u14_battery_and_rules import axis_stats
from v3paths import RESULTS as OUT; B, SEED = 200_000, 20261237; P = list(vc.PRIMARY)
SETTING = re.compile(r"\s*\((?:[^()]*\b(?:reasoning|effort|xhigh|high|medium|low|minimal|max|preview)\b[^()]*)\)", re.I)


def corrected_key(name):
    b = SETTING.sub("", str(name)); return re.sub(r"\s+(xhigh|high|medium|low|minimal)$", "", b, flags=re.I).strip()


def rows_of(df):
    """The archived rows, the strict rows of the frozen plan and the strict rows under the corrected key."""
    df = df.copy(); df["base_ok"] = df["name"].map(corrected_key); d = df.assign(_ii=df["intelligenceIndex"].fillna(-np.inf)); G = {g: vc.grid(df, g) for g in ("G96", "G89", "G86")}
    top = d.sort_values("_ii", ascending=False).groupby("base_ok", as_index=False).head(1); C = top.sort_values("base_ok").dropna(subset=P).reset_index(drop=True).copy()
    C["days"] = (C["releaseDate"] - df["releaseDate"].min()).dt.days.astype(float); C["base"] = C["base_ok"]; G["Gc"] = C; return df, G


def intervals(D, labels, seed):
    """Percentile limits of the mean of every column of D (rows x columns), whole units resampled."""
    _, inv = np.unique(np.asarray(labels).astype(str), return_inverse=True); u = inv.max() + 1; A = np.zeros((u, len(D))); A[inv, np.arange(len(D))] = 1; S, cnt = A @ D, A.sum(1); rng = default_rng(seed); M = []
    for _ in range(10):
        c = rng.multinomial(u, np.full(u, 1 / u), size=B // 10).astype(float); M.append(((c @ S) / (c @ cnt)[:, None]).astype(np.float32))
    return np.percentile(np.concatenate(M), [2.5, 97.5], axis=0), u


def contrasts(oof, G, pairs, learner, targets):
    E = {r: vc.sq_err_matrix(oof, r, learner, targets, len(G)) for r in {x for p in pairs for x in p}}; return {p: (E[p[0]] - E[p[1]]).T for p in pairs}


def main():
    df, G = rows_of(vc.load()); rows = []
    top_name = df.assign(_ii=df["intelligenceIndex"].fillna(-np.inf)).sort_values("_ii", ascending=False).groupby("base").head(1).set_index("base")
    g89 = G["G89"]; borrowed = [(b, [c for c in P if pd.isna(top_name.loc[b, c])]) for b in g89["base"]]; borrowed = [(b, c) for b, c in borrowed if c]
    for g, d in G.items():
        ok = d["name"].map(corrected_key); rows.append(dict(rows=g, n=len(d), base_models_archived_key=d["base"].nunique(), base_models_corrected_key=ok.nunique(), counted_twice="; ".join(sorted(ok[ok.duplicated()].unique())) if g != "G96" else "",
                                                            rows_with_borrowed_scores=len(borrowed) if g == "G89" else 0, borrowed="; ".join(f"{b}: {', '.join(c)}" for b, c in borrowed) if g == "G89" else ""))
    k96 = G["G96"]["name"].map(corrected_key); arch = G["G96"]["base"]; pd.DataFrame(rows).to_csv(f"{OUT}/u16_rows.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False)); print("G96 base models with several rows:", k96.value_counts()[lambda s: s > 1].to_dict(), "| split by the archived key:", sorted({k for k in k96.unique() if arch[k96 == k].nunique() > 1}))
    plan = []
    def add(g, q, v, lo=np.nan, hi=np.nan, unit=""): plan.append(dict(rows=g, quantity=q, value=v, ci_lo=lo, ci_hi=hi, unit=unit, status="unplanned"))
    for g in ("G89", "G86", "Gc"):
        d = G[g]; X = d[P].values.astype(float); Z = vc.zmat(X); A = vc.date_adjust(Z, d["days"].values)
        for s, M in (("raw", Z), ("dateadj", A)):
            R = np.corrcoef(M, rowvar=False); psi = np.clip(1 - (vc.fa_fit(M, 3, None).loadings_ ** 2).sum(1), 0.005, 1); L = vc.ml_multistart(R, 3, 0.005, 100, seed=3, extra_starts=[psi])[0]; ssl = (L ** 2).sum(0)
            add(g, f"H1 share at three factors, {s}", 100 * ssl.max() / ssl.sum()); add(g, f"factors by parallel analysis, {s}", vc.pa_k(M)[0]); add(g, f"first eigenvalue share, {s}", 100 * np.linalg.eigvalsh(R)[-1] / 12)
        q = {r["quantity"]: r["value"] for r in plan if r["rows"] == g}; add(g, "H2(ii) drop, lowest discrepancy", q["H1 share at three factors, raw"] - q["H1 share at three factors, dateadj"])
        for r in drop_bootstrap(d, 2000).itertuples():
            if r.unit != "base_model":
                add(g, "H2(ii) drop, single start", r.point, r.ci_lo, r.ci_hi, r.unit)
        R = np.corrcoef(Z, rowvar=False); lam = vc.ml_fast(R, 1)[0][:, 0]; f = Z @ np.linalg.solve(R, lam); add(g, "H2(i) R2 of the one-factor score on release date", np.corrcoef(f, d["days"])[0, 1] ** 2)
        for h in ("reported", "logit", "rank", "normal"):
            N = vc.zmat(rescale(X, h, P)); a = axis_stats(N, pd.DataFrame(X).skew().values)
            add(g, f"parabola share, {h}", 100 * a[3]); add(g, f"second eigenvalue, {h}", a[1])
            for s, M in (("raw", N), ("dateadj", vc.date_adjust(N, d["days"].values))):
                _, t, rk, sh, _ = v7_v11.block_stats_from_E(v7_v11.resid_matrix(np.corrcoef(M, rowvar=False), "factor"), 4); add(g, f"rank of the economic four of 495, {h}, {s}", rk)
        for h in ("reported", "logit", "rank", "normal"):
            H = d.copy(); H[P] = rescale(X, h, P)
            for ln in (("ridge", "elasticnet") if h == "reported" else ("ridge",)):
                oof, _ = vc.run_lobo(H, vc.ECON5, "eleven", ["mean", "f1"], [ln]); D = contrasts(oof, H, [("mean", "f1")], ln, vc.ECON5)[("mean", "f1")]; Y = np.column_stack([D.mean(1), D])
                for unit, lab in (("base_model", np.arange(len(d))), ("developer", d["developer"].values)):
                    (lo, hi), _ = intervals(Y, lab, SEED); add(g, f"H4 pooled five, {h}, {ln}", Y[:, 0].mean(), lo[0], hi[0], unit); add(g, f"H4 members above zero of five, {h}, {ln}", int((lo[1:] > 0).sum()), unit=unit)
    T = pd.DataFrame(plan); T.to_csv(f"{OUT}/u16_plan.csv", index=False)
    # the 96 configurations with the corrected key
    H = G["G96"].copy(); H["base"] = k96.values; O = pd.read_csv(f"{OUT}/oof_linear_V1.csv.gz"); O = O[(O.grid == "G96") & (O.learner == "ridge")]; rows = []; pairs = [("mean", "f1"), ("f1", "k3"), ("mean", "k3")]
    for ts, tg in (("economic4", vc.ECON4), ("economic5", vc.ECON5), ("nonecon8", vc.NONECON8)):
        for fold, oof in (("random folds", O), ("folds grouped by base model", vc.run_lobo(H, tg, "eleven", ["mean", "f1", "k3"], ["ridge"], scheme="group_base")[0])):
            D = contrasts(oof, H, pairs, "ridge", list(tg)); Y = np.column_stack([D[p].mean(1) for p in pairs]); (lo, hi), u = intervals(Y, H["base"], SEED + 1)
            rows += [dict(rows="G96", folds=fold, target_set=ts, contrast="->".join(p), unit="base_model, corrected key", n_units=u, B=B, dmse=Y[:, j].mean(), ci_lo=lo[j], ci_hi=hi[j], status="unplanned") for j, p in enumerate(pairs)]
    I = pd.DataFrame(rows); I.to_csv(f"{OUT}/u16_intervals.csv", index=False); return T, I


if __name__ == "__main__":
    T, I = main(); pd.set_option("display.width", 220); pd.set_option("display.max_rows", 300)
    print(T.assign(col=T["rows"] + np.where(T.unit == "", "", " " + T.unit)).pivot_table(index="quantity", columns="col", values=["value", "ci_lo", "ci_hi"], aggfunc="first").round(4).to_string()); print(I.round(4).to_string(index=False))
