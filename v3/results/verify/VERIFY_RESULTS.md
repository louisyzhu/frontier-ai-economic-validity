# Independent verification of the round 1 numbers, version 3 of One Capability or Many?

Recomputed from `data/processed/aa_analysis_models.csv` (421 rows, sha256 `0c78f8c64b142825`) with code written from the written definitions alone. Environment is Python 3.13.18, numpy 2.4.6, pandas 3.0.3, scipy 1.18.0, scikit-learn 1.9.0, factor_analyzer 0.5.1, one thread. Every number below is read by `s04_write_results.py` from the JSON files that the analysis scripts saved.

## A. Grid counts

| Grid | Rows | Base models | Developers |
|---|---|---|---|
| G96 | 96 | 89 | 21 |
| G89 | 89 | 89 | 21 |

## B. Parallel analysis on G96 (1000 normal matrices of shape 96 x 12, 95th percentile by position)

| Matrix | Retained | Eigenvalue 1 | Threshold 1 | Eigenvalue 2 | Threshold 2 |
|---|---|---|---|---|---|
| G96 raw | 1 | 9.525393 | 1.791521 | 0.912044 | 1.568425 |
| G96 date-adjusted | 1 | 8.429406 | 1.791521 | 1.310750 | 1.568425 |

## C. ML factor models on G96, k = 1 to 5 (n = 96 in chi2 and BIC)

**G96 raw.** k minimising BIC = **4** (alt psi gives 4).

| k | F | chi2 | df | q | BIC | chi2, alt psi | BIC, alt psi | Uniquenesses on the 0.005 bound |
|---|---|---|---|---|---|---|---|---|
| 1 | 3.629897 | 344.840223 | 54 | 24 | 454.384580 | 344.840222 | 454.384579 | 0 |
| 2 | 1.927313 | 183.094764 | 43 | 35 | 342.846951 | 183.094764 | 342.846951 | 0 |
| 3 | 1.009232 | 95.876996 | 33 | 45 | 301.272665 | 95.876941 | 301.272610 | 1 |
| 4 | 0.423527 | 40.235072 | 24 | 54 | 286.709874 | 40.235072 | 286.709874 | 0 |
| 5 | 0.172483 | 16.385880 | 16 | 62 | 299.375468 | 16.385879 | 299.375466 | 1 |

**G96 date-adjusted.** k minimising BIC = **3** (alt psi gives 3).

| k | F | chi2 | df | q | BIC | chi2, alt psi | BIC, alt psi | Uniquenesses on the 0.005 bound |
|---|---|---|---|---|---|---|---|---|
| 1 | 3.404581 | 323.435234 | 54 | 24 | 432.979590 | 323.435234 | 432.979590 | 0 |
| 2 | 1.578339 | 149.942225 | 43 | 35 | 309.694412 | 149.942225 | 309.694411 | 0 |
| 3 | 0.771424 | 73.285266 | 33 | 45 | 278.680934 | 73.285002 | 278.680670 | 1 |
| 4 | 0.350764 | 33.322587 | 24 | 54 | 279.797390 | 33.322587 | 279.797390 | 0 |
| 5 | 0.174710 | 16.597479 | 16 | 62 | 299.587066 | 16.597475 | 299.587063 | 2 |

Main columns take psi as the bounded uniquenesses at which the library optimiser stops. The alt columns take psi = 1 - communality. See note 4.

## D. First-factor share at k = 3 (unrotated ML)

| Matrix | Share, library fit | F, library fit | Share at the lowest F found | Lowest F found |
|---|---|---|---|---|
| G96 raw | 0.745440 | 1.009232 | 0.745440 | 1.009232 |
| G96 date-adjusted | 0.596351 | 0.771424 | 0.596351 | 0.771424 |
| G89 raw | 0.902338 | 0.987512 | 0.847709 | 0.945959 |
| G89 date-adjusted | 0.661317 | 0.712356 | 0.661311 | 0.712356 |

The first column is the quantity the definition names. On G89 raw the library fit is a local optimum (failure 1). All four shares move with the 0.005 bound (failure 2).

## E. Ridge, leave-one-benchmark-out, G96

| Contrast | Economic four | Other eight |
|---|---|---|
| dMSE(mean->f1) | +0.024326 | -0.010224 |
| dMSE(f1->k3) | +0.013015 | +0.058241 |
| dMSE(mean->k3) | +0.037342 | +0.048018 |
| dMSE(k3->raw) | +0.022494 | +0.053062 |

Per-target dMSE(mean->f1), economic targets.

| gdpval_elo | terminalbenchV21 | tauBanking | tau2 |
|---|---|---|---|
| +0.018024 | +0.037387 | +0.030020 | +0.011874 |

## F. Bootstrap intervals for the pooled economic contrasts, G96 (B = 2000, percentiles 2.5 and 97.5)

| Contrast | Point | Configuration lower | Configuration upper | Developer lower | Developer upper |
|---|---|---|---|---|---|
| dMSE(mean->f1) | +0.024326 | +0.013868 | +0.035271 | +0.014519 | +0.035555 |
| dMSE(f1->k3) | +0.013015 | -0.008515 | +0.032344 | -0.015713 | +0.032103 |
| dMSE(mean->k3) | +0.037342 | +0.016322 | +0.055701 | +0.010790 | +0.057166 |

## G. Mean out-of-fold R2, G96

| Targets | mean | f1 | k3 | raw |
|---|---|---|---|---|
| Economic four | 0.770954 | 0.794913 | 0.807663 | 0.829792 |
| Other eight | 0.740918 | 0.731068 | 0.787658 | 0.839804 |

## H. Block statistic T on the one-factor residual matrix, G96 (495 blocks of four)

| Matrix | T(economic) | Rank from the top | Share at or above |
|---|---|---|---|
| G96 raw | 0.004813 | 180 | 0.363636 |
| G96 date-adjusted | 0.006644 | 178 | 0.359596 |

## I. Ridge, leave-one-benchmark-out, G89

| Contrast | Economic four | Other eight |
|---|---|---|
| dMSE(mean->f1) | +0.025004 | -0.004546 |
| dMSE(f1->k3) | +0.012776 | +0.059612 |
| dMSE(mean->k3) | +0.037781 | +0.055066 |

## Ambiguous points and the reading taken

1. **Base key, trailing token.** I used `\s+(?:high|medium|low|minimal)\s*$`, case-insensitive. A single-space form and the absence of any trailing rule give the same grouping (320 keys on the 421 rows, 89 on G96). The rule changes one name, 'Devstral Medium', and the shortened key merges with no other model.
2. **G89 order and ties.** I used the default pandas sort, and a stable sort returns an identical G89. `groupby` returns the groups in alphabetical key order and I kept that order, so the outer folds on G89 are cut on it. Three of the 89 rows take at least one of the twelve scores from a lower-ranked configuration of the same base model. Days for a G89 row come from the release date that `first()` returns.
3. **Retained count.** The number of eigenvalues above their thresholds and the number of leading eigenvalues above them coincide on both matrices. Both matrices face the same thresholds, since shape and seed are the same.
4. **psi in the discrepancy F.** FactorAnalyzer keeps the loadings and discards the bounded uniquenesses. I replayed its optimiser call with the same start, bounds and options and took the vector it stops at. The replayed loadings equal `loadings_` to 1e-16. The main chi2 and BIC columns use that psi. The alt columns use psi = 1 - communality, the value `get_uniquenesses()` returns. The two differ where a uniqueness sits on the 0.005 bound (k = 3 and k = 5), by at most 0.0003 in chi2, and they select the same k.
5. **n for the date-adjusted matrix.** n = 96 enters chi2 and BIC on both matrices.
6. **First factor.** Column 0 of `loadings_`. The library orders unrotated ML factors by their sum of squared loadings.
7. **Bootstrap.** A fresh `default_rng(42)` for every interval and every unit. Index vectors address rows in grid order. Percentiles use the numpy default interpolation. Sequential draws, one block draw of shape (B, n) and `rng.choice` return identical index vectors.
8. **Fits inside folds.** FactorAnalyzer received the standardised training-fold predictors as a numpy array. The factor scores enter the ridge unscaled, as the definition states.

## Failures and fragile points

1. **G89 raw at k = 3 (item D).** The library fit stops at a local optimum of the likelihood, with F = 0.987512 and share 0.902338. Inside the same bounds my optimiser (analytic gradient, 16 starts) reaches F = 0.945959 with share 0.847709. Of 300 random starts 73 reach the lower solution and 227 reach the library's. The library optimiser lands on the upper solution from its default start, from a 0.5 start and under tighter tolerances. On every other matrix and k from 1 to 5 the library fit matches my optimiser to 9e-09 in F.
2. **The share of item D moves with the 0.005 bound.** At the lowest F the k = 3 fit of every one of the four matrices has the `critpt` uniqueness on the bound. Table D uses the 0.005 bound, as defined. The table under this list gives the share from my optimiser at other bounds. The G96 raw minus date-adjusted gap reads 14.0 points at a 0.01 bound, 14.9 at 0.005, 10.9 at 0.001 and 9.0 at 1e-6.
3. **Local optima inside training folds.** The library's three-factor fit sits above the lowest F my optimiser finds in 4 of 60 target-folds on G96 and 9 of 60 on G89 (0 and 0 for the one-factor fit). Items E, F, G and I use the library fit, as defined. With the lower-F solution in those folds, G96 economic dMSE(f1->k3) moves from +0.013015 to +0.013382 and dMSE(mean->k3) from +0.037342 to +0.037708. The G89 economic values stay at +0.012776 and +0.037781. The G89 other-eight dMSE(mean->k3) moves from +0.055066 to +0.055631.
4. **Rounding-level sensitivity in one G89 fold.** For target `gpqa`, fold 4, the library ends at another optimum (F = 0.898345 against 0.876935) when it receives the training-fold correlation matrix in place of the scores, an input difference of 6e-16. The G89 other-eight values then read +0.060031 for dMSE(f1->k3) and +0.055485 for dMSE(mean->k3). Raw scores in place of standardised scores change no contrast by more than 5e-07 on either grid. The correlation-matrix input changes no G96 contrast by more than 9e-08 and no G89 economic contrast by more than 2e-07.
5. **Monte Carlo noise in the interval limits.** Over 40 other seeds the SD of a limit in table F lies between 0.0003 and 0.0010. The limits are firm to about three decimals.
6. **Checks that passed.** No factor fit raised a convergence warning. GridSearchCV with Ridge agrees with my own closed-form ridge and my own inner folds to 5e-15 in every prediction, with 0 penalty mismatches in 480 selections. A second derivation of E, F, G and I from the saved out-of-fold errors agrees to 1e-16.

First-factor share at k = 3 by lower bound on the uniquenesses (my optimiser, lowest F of 16 starts, context for failure 2).

| Matrix | bound 0.02 | bound 0.01 | bound 0.005 | bound 0.002 | bound 0.001 | bound 0.0001 | bound 1e-06 |
|---|---|---|---|---|---|---|---|
| G96 raw | 0.880933 | 0.828439 | 0.745440 | 0.654668 | 0.616778 | 0.580146 | 0.576004 |
| G96 date-adjusted | 0.787815 | 0.687953 | 0.596351 | 0.530661 | 0.508120 | 0.487897 | 0.485684 |
| G89 raw | 0.897216 | 0.884191 | 0.847709 | 0.729795 | 0.657709 | 0.582781 | 0.574301 |
| G89 date-adjusted | 0.831699 | 0.781267 | 0.661311 | 0.549915 | 0.512185 | 0.479701 | 0.476243 |

## Disclosures

1. `PLAN_v3_round1.md`, which the brief told me to read, carries a table of locked values from the earlier round. I tuned nothing to them. Where they overlap with my output they agree at the printed precision, with one exception. The plan prints the configuration interval for G96 dMSE(mean->k3) as [+0.0164, +0.0559], and definition 9 gives [+0.0163, +0.0557].
2. While my cells ran, the compute tool's run records listed the names of files that another job was writing under `results/v3_round1/`. The tool reports every file that changes in the shared work folder. I opened none of them.

## Files in `<verify>/`

| File | Content |
|---|---|
| `vcommon.py` | Grids, standardisation, date adjustment, parallel analysis, ML factor helpers, block statistic |
| `s01_grids_factor.py`, `res_s01.json` | Items A, B, C, D, H |
| `s01b_g89_k3_diagnostic.py`, `s01c_g89_k3_confirm.py`, `s01d_bound_sensitivity.py` | Library fit against my optimiser on every matrix and k. The two solutions on G89 raw at k = 3. The share under other bounds |
| `s02_lobo.py`, `res_s02_G96.json`, `res_s02_G89.json`, `oof_G96.npz`, `oof_G89.npz` | Items E, F, G, I and the out-of-fold errors |
| `s03_sensitivity.py`, `s03b_checks.py`, `s03c_input_form.py`, `s03d_boot_enumeration.py` | Sensitivity and second derivations |
| `s04_write_results.py` | Writes this file and `VERIFY_RESULTS.csv` (one row per reported number) |
| `G96_grid.csv`, `G89_grid.csv` | The two grids as built |
