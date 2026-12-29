#!/usr/bin/env python3
"""Two checks for anyone who finds a second dimension in a table of benchmark scores.

    python scale_check.py scores.csv [--id COLUMN] [--tables 2000] [--seed 0]

The CSV has one row per model and one numeric column per benchmark. Rows with a missing score are dropped.

Check 1 asks whether the second dimension is the same one on ranks. It compares the weights of the benchmarks on the second
dimension of the scores as reported with those on the second dimension of their ranks. The dimension passes if Tucker's
congruence coefficient of the two sets of weights is at least 0.85.

Check 2 asks whether the second dimension is larger than one ability would leave. One simulated ability, together with
noise, ranks the models on every benchmark, and each benchmark keeps its own observed scores. The 95th percentile of the
second eigenvalue over these tables is called its limit. The dimension passes if its eigenvalue exceeds the limit on the
reported scale and on ranks.

A second dimension that passes both checks is established. Otherwise it is not established, which does not mean absent. The
checks often miss a second ability that ranks the models much as the first does.

The output also gives the curve share, which is the part of the variance of the second dimension that a parabola in the
first explains, and the misfit of one factor, which is the mean absolute residual correlation. The misfit is more sensitive
than the second eigenvalue, but it says only that one factor is not enough. Two closely related benchmarks can raise both, so
the weights of an established dimension should be read before it is called an ability.

Needs numpy, pandas and scipy.
"""
import argparse, sys
import numpy as np, pandas as pd
from scipy import stats

SCALES = ("reported", "ranks")


def standardise(X):
    return (X - X.mean(0)) / X.std(0)


def one_factor(R, iterations=2000, tol=1e-10):
    """least-squares loadings of one factor on the correlations between different benchmarks"""
    p = len(R); O = R * (1 - np.eye(p)); l = np.sqrt(np.clip(O.sum(1) / (p - 1), 0.01, None))
    for _ in range(iterations):
        old = l.copy()
        for j in range(p):
            l[j] = np.clip(O[j] @ l / (l @ l - l[j] ** 2), -0.9975, 0.9975)
        if np.abs(l - old).max() < tol:
            break
    return l


def describe(X):
    """share of the first dimension, second eigenvalue, curve share, misfit of one factor, weights on the second dimension"""
    R = np.corrcoef(X, rowvar=False); w, V = np.linalg.eigh(R); Z = standardise(X); a, b = Z @ V[:, -1], Z @ V[:, -2]
    D = np.column_stack([np.ones_like(a), a, a ** 2]); r = b - D @ np.linalg.lstsq(D, b, rcond=None)[0]; l = one_factor(R); up = np.triu_indices(len(R), 1)
    return w[-1] / len(w), w[-2], 1 - (r @ r) / ((b - b.mean()) @ (b - b.mean())), np.abs((R - np.outer(l, l))[up]).mean(), V[:, -2]


def scale_check(X, tables=2000, seed=0):
    X = np.asarray(X, float); n, p = X.shape; rng = np.random.default_rng(seed)
    V = np.linalg.eigh(np.corrcoef(X, rowvar=False))[1][:, -1]; s = np.sign(V * np.sign(V.sum())); s[s == 0] = 1; X = X * s      # every benchmark points the same way as the first dimension
    read = {"reported": lambda Y: Y, "ranks": lambda Y: stats.rankdata(Y, axis=0)}; data = {k: describe(f(X)) for k, f in read.items()}
    normal = stats.norm.ppf((stats.rankdata(X, axis=0) - 0.5) / n); lam = one_factor(np.corrcoef(normal, rowvar=False)); ordered = np.sort(X, axis=0); sim = {k: np.empty((tables, 3)) for k in read}
    for i in range(tables):
        L = rng.standard_normal((n, 1)) * lam + rng.standard_normal((n, p)) * np.sqrt(1 - lam ** 2); Y = np.take_along_axis(ordered, L.argsort(0).argsort(0), axis=0)
        for k, f in read.items():
            sim[k][i] = describe(f(Y))[1:4]
    limit = {k: np.percentile(sim[k], 95, axis=0) for k in sim}; congruence = abs(data["reported"][4] @ data["ranks"][4]); one, two = congruence >= 0.85, all(data[k][1] > limit[k][0] for k in read)
    return dict(models=n, benchmarks=p, reversed=int((s < 0).sum()), data=data, simulated=sim, limit=limit, congruence=congruence, check_1=one, check_2=two, established=one and two)


def report(r, names):
    print(f"{r['models']} complete models, {r['benchmarks']} benchmarks" + (f", {r['reversed']} reversed so that all point the same way" if r["reversed"] else ""))
    d, s, t = r["data"], r["simulated"], r["limit"]; row = lambda lab, a, b: print(f"{lab:56}{a:>18}{b:>18}"); print(); row("", "reported scale", "ranks")
    row("first dimension, share of the variance (%)", *[f"{100 * d[k][0]:.0f}" for k in SCALES]); row("second dimension, share of the variance (%)", *[f"{100 * d[k][1] / r['benchmarks']:.1f}" for k in SCALES])
    row("second eigenvalue", *[f"{d[k][1]:.2f}" for k in SCALES]); row("  its limit with one ability", *[f"{t[k][0]:.2f}" for k in SCALES])
    row("curve share (%)", *[f"{100 * d[k][2]:.0f}" for k in SCALES]); row("  with one ability, median and central 90%", *["{:.0f} [{:.0f}, {:.0f}]".format(*(100 * np.percentile(s[k][:, 1], [50, 5, 95]))) for k in SCALES])
    row("misfit of one factor", *[f"{d[k][3]:.3f}" for k in SCALES]); row("  its limit with one ability", *[f"{t[k][2]:.3f}" for k in SCALES])
    print("\nweights on the second dimension (sign aligned)"); a, b = d["reported"][4], d["ranks"][4]; b = b * np.sign(a @ b)
    for i in np.argsort(a):
        print(f"  {names[i]:54}{a[i]:>18.2f}{b[i]:>18.2f}")
    say = lambda ok: "passes" if ok else "fails"; print(f"\nCheck 1, same dimension on ranks: congruence {r['congruence']:.2f}, {say(r['check_1'])} (0.85 needed)\nCheck 2, larger than one ability leaves on both scales: {say(r['check_2'])}")
    print("\nThe second dimension is " + ("established. It now needs an explanation, since the checks do not say what it measures. Two closely related benchmarks can also produce it, so look at the weights above." if r["established"] else "not established. This does not mean that it is absent."))


def main():
    a = argparse.ArgumentParser(description="Two checks for a second dimension in a table of benchmark scores."); a.add_argument("csv"); a.add_argument("--id", help="column that names the models"); a.add_argument("--tables", type=int, default=2000); a.add_argument("--seed", type=int, default=0); q = a.parse_args()
    T = pd.read_csv(q.csv); T = T.drop(columns=[q.id]) if q.id else T; T = T.select_dtypes("number"); n = len(T); T = T.dropna(); T = T.loc[:, T.std() > 0]
    if n > len(T):
        print(f"{n - len(T)} rows with a missing score were dropped")
    if T.shape[0] < 20 or T.shape[1] < 5:
        sys.exit("The checks need at least 20 complete models and 5 benchmarks.")
    report(scale_check(T.values, q.tables, q.seed), list(T.columns))


if __name__ == "__main__":
    main()
