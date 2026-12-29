"""Fit the basic-and-advanced-tasks process to the 66 + 66 correlations of the data (reported scale and normal scores)
with the observed margins imposed, at a fixed correlation r between the normal scores of the two abilities.
r = 1 is one ability (both task types are increasing functions of one variable), r < 1 is two abilities."""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from scipy.stats import norm
from scipy.optimize import least_squares
from psylib import *

_c, _X = load96()
SX = np.sort(_X, axis=0)
SN = np.sort(normal_scores(_X), axis=0)
OBS = np.concatenate([corr(_X)[IU], corr(normal_scores(_X))[IU]])
REP = 40
N = 96 * REP
_g = np.random.default_rng(2718)
T0, U0, V0, E0 = _g.normal(size=N), _g.normal(size=N), _g.normal(size=N), _g.normal(size=(N, 12))
# antithetic-free common random numbers, standardised
for arr in (T0, U0, V0):
    arr -= arr.mean(); arr /= arr.std()


def abilities(t, e1, e2, r, th):
    aA, lsA, aB, lsB = th[:4]
    u = np.sqrt(r) * t + np.sqrt(1 - r) * e1
    v = np.sqrt(r) * t + np.sqrt(1 - r) * e2
    return norm.cdf(aA + np.exp(lsA) * u), norm.cdf(aB + np.exp(lsB) * v)


def latent(A, B, th, E):
    w = 1 / (1 + np.exp(-th[4:16])); s = np.exp(th[16:28])
    tau = np.clip(A[..., None] * (1 - w) + B[..., None] * w, 1e-7, 1 - 1e-7)
    return np.log(tau / (1 - tau)) + s * E


def model_corr(th, r):
    A, B = abilities(T0, U0, V0, r, th)
    Y = latent(A, B, th, E0)
    R = np.argsort(np.argsort(Y, axis=0), axis=0) // REP
    a = np.take_along_axis(SX, R, axis=0); b = np.take_along_axis(SN, R, axis=0)
    return np.concatenate([corr(a)[IU], corr(b)[IU]])


def fit(r, th0, max_nfev=60):
    f = lambda th: np.concatenate([model_corr(th, r) - OBS, 0.01 * (th - th0)[4:16] / 3, 0.01 * (th - th0)[16:28] / 2, 0.01 * th[:4] / 3])
    lo = np.concatenate([[-1, -1.5, -4, -1.5], np.full(12, -6.0), np.full(12, -3.0)])
    hi = np.concatenate([[3, 1.2, 1, 1.2], np.full(12, 6.0), np.full(12, 1.5)])
    return least_squares(f, np.clip(th0, lo + 1e-3, hi - 1e-3), bounds=(lo, hi), diff_step=0.03, max_nfev=max_nfev, x_scale="jac")


def start(kind=0):
    order = np.argsort(np.argsort(skewness(_X))) / 11
    w = np.clip(order, .04, .96)
    return np.concatenate([[1.0, 0.0, -1.5, 0.0], np.log(w / (1 - w)), np.full(12, np.log(0.5 + 0.1 * kind))])


def draw_fit(th, r, m, rng, n=96):
    t, e1, e2 = rng.normal(size=(m, n)), rng.normal(size=(m, n)), rng.normal(size=(m, n))
    A, B = abilities(t, e1, e2, r, th)
    return latent(A, B, th, rng.normal(size=(m, n, 12)))
