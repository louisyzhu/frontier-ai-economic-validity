# Analysis plan, version 3 of One Capability or Many?, round 1

Sections 3 to 7 of the brief of 27 December 2026, saved before any analysis of the round ran.

## 3. Fixed protocol

Hold every element below fixed unless an item states a change.

| Element | Value |
|---|---|
| Repository | Public HEAD `dc2103e` of 5 October 2026. Your November run sat on `946ce84`, and the two later commits changed documentation. Move to `dc2103e`, run the notebook with `FULL=True`, and confirm that its assertions pass before any new analysis. If your session no longer holds the repository, clone it from `https://github.com/louisyzhu/frontier-ai-economic-validity` |
| Data | `data/processed/aa_analysis_models.csv`, 421 rows |
| Benchmarks | The twelve `primary` columns of notebook cell 19 |
| Grid G96 | Rows complete on the twelve columns. Expected n = 96 |
| Grid G89 | The archived deduplication of cell 58, then complete on twelve. Expected n = 89 |
| Grid G86 | One row per base key, taken as the single row with the highest `intelligenceIndex` and with no filling from other rows, then complete on twelve. Expected n = 86. Report the count you get |
| Grid D409 | Rows complete on the nine `dense9` columns. Expected n = 409 |
| Base model | The archived key `_dd_base_key(name)`. Expected 89 on G96 |
| Developer | `modelCreatorName`. Expected 21 on G96 |
| Economic four | `gdpval_elo`, `terminalbenchV21`, `tauBanking`, `tau2` |
| Economic five | The economic four with `terminalbenchHard`, which the plan's taxonomy placed in the economic block |
| Non-economic eight | The other eight columns |
| Standardisation | z-scores with `ddof=0` on the grid in use, and inside the training fold for prediction |
| Date adjustment | OLS on days since the earliest release in the file, as in cell 25. Inside folds the coefficients come from the training fold, as in your November item 4 |
| Factor models | `FactorAnalyzer(method="ml")` with the archived shim, and oblimin wherever a rotation is named |
| Prediction protocol | Cell 41. Outer `KFold(5, shuffle=True, random_state=0)`, inner `GridSearchCV(cv=5)`, the archived hyperparameter grids, and the target standardised by the training-fold mean and SD |
| Contrast | ΔMSE(A→B) = MSE(A) − MSE(B), so a positive value favours B. A pooled value averages the per-target differences |
| Bootstrap | B = 2000, percentile limits at 2.5 and 97.5, and a fresh `default_rng(42)` for each table |
| Resampling units | `configuration`, `base_model` and `developer`. A cluster draw resamples group labels with replacement and carries every (target, row) difference of each drawn group |
| Failed fits | Record every non-converged fit and every Heywood case. Set the affected cell to missing, count it, and never drop it silently |

The values below are locked for cross-checks, and none of them may be altered.

| Quantity | Value |
|---|---|
| G96, ridge, pooled economic ΔMSE(mean→k3) | +0.0373, configuration interval [+0.0164, +0.0559] |
| Per target, same contrast | `gdpval_elo` +0.0263, `terminalbenchV21` +0.0284, `tauBanking` +0.0564, `tau2` +0.0383 |
| Other learners, pooled economic | elastic net +0.0356, random forest −0.2305, gradient boosting −0.1842 |
| G89, ridge, pooled economic | +0.0378 |
| Economic block withheld, ridge | k = 3 with Terminal-Bench Hard +0.0237, k = 3 without it +0.0300, parallel analysis in fold with it +0.0192, without it −0.0208 |
| Date-adjusted, ridge, pooled economic | +0.0326 |
| First-factor share (cell 23) | G96 raw 74.5%, date-adjusted 59.6%. G89 raw 90.2%, date-adjusted 66.1% |
| Parallel analysis on G96 raw | First eigenvalue 9.525 against 1.792, second 0.912 against 1.568 |
| H2(ii) drop | 14.9 points, configuration bootstrap [−5.3, +32.7], P(drop ≥ 15) = 0.346 |
| Archived k sweep, no generating code | k = 2 +0.0214, k = 3 +0.0373, k = 4 +0.0581, k = 5 +0.0588 |
| Archived factor-count table, no generating code | Parallel analysis 1, Kaiser 1, scree 1, BIC 4 |

## 4. Tier A. What the public thread promised

### V1. Representations and contrasts

Build each predictor below inside the training fold from the standardised predictors of the pool. The pool is the other eleven benchmarks unless an item states a change.

| Name | Definition |
|---|---|
| `mean` | The archived `ii_meanidx` |
| `f1` | One-factor ML model with no rotation. Weights W = R⁻¹λ, score ZW, sign aligned to `mean` |
| `pc1` | First principal component of the training-fold correlation matrix, sign aligned to `mean` |
| `k2`, `k3`, `k4`, `k5` | The archived rung (iv) code with k set to 2, 3, 4 and 5 |
| `k3reg` | k = 3 with regression weights W = R⁻¹ΛΦ |
| `kpa` | k chosen inside the training fold by the archived `parallel_analysis` with `n_iter=1000` and `seed=42`. Use `f1` when the choice is one and the archived code at that k otherwise |
| `raw` | All standardised predictors of the pool |

Report these contrasts as ΔMSE with intervals at the three resampling units.

| Label | Contrast | Reading |
|---|---|---|
| c1 | mean→kpa | H4 at the plan's factor-count rule |
| c2 | mean→f1 | Effect of weighting within one dimension |
| c3 | mean→pc1 | The same with a component score |
| c4 | f1→k3 | Effect of further dimensions |
| c5 | mean→k3 | Version 2's contrast |
| c6 | mean→k2, mean→k4, mean→k5 | Regenerates the k sweep with code |
| c7 | k3→k3reg | Effect of the scoring form |
| c8 | k3→raw | What three factors leave unused |

Run c1 to c5 under all four learners and c6 to c8 under ridge and elastic net. Report each contrast per target and pooled over the economic four, the non-economic eight and all twelve. Run every contrast on G96, then run c1, c2, c4 and c5 on G89 under all four learners and on G86 under ridge.

Report also the selected k of `kpa` for every target and fold, the fold-level correlation of `f1` and of `pc1` with `mean`, and the test RMSE and R² of every representation under ridge for every target.

Three checks must pass before the item is returned. On G96 under ridge, c5 reproduces +0.0373 pooled and the four per-target values. The `k3` rows reproduce the `iv_kfac` rows of the canonical table within 5e-4. On G89 under ridge, c5 reproduces +0.0378.

### V2. Factor-count evidence with code

Compute everything below on four correlation matrices, namely raw and date-adjusted scores on G96 and on G89.

1. Eigenvalues, the archived parallel-analysis thresholds and the count retained.
2. ML factor models for k = 1 to 5. For each, report the discrepancy F, χ² = (n − 1)F, df = ((p − k)² − (p + k))/2 and the p-value. Report also the free parameters q = pk + p − k(k − 1)/2, BIC = χ² + q ln n, AIC = χ² + 2q and RMSEA = sqrt(max(χ² − df, 0)/(df (n − 1))). Record the smallest uniqueness, a Heywood flag when that uniqueness falls below 0.005, and a convergence flag. Report the k that minimises BIC and the k that minimises AIC.
3. Velicer's minimum average partial and the count it selects.
4. Held-out Gaussian log-likelihood by k, from 20 repetitions of `KFold(5, shuffle=True)` over rows with seeds 0 to 19. Fit the model on training rows standardised in the fold, floor uniquenesses at 0.005, and average the log-density of the test rows under N(0, ΛΛᵀ + Ψ). Report the mean and SD across repetitions for each k, the k with the highest mean, and the share of repetitions that select each k.
5. The first-factor share of cell 23 under extraction at k = 1 to 5, beside the first-eigenvalue share of the correlation matrix.
6. Oblimin pattern loadings and factor correlations at k = 2, 3 and 4. For each solution, evaluate the H3 loading rule on every factor, once for the economic four and once for the economic five. The rule holds on a factor when every benchmark of the block loads at 0.40 or above on it and each of those loadings exceeds that benchmark's loadings on the other factors.

State in the notes which k each rule selects on each matrix. State also whether the archived statement that the BIC is minimised at k = 4 reproduces under the definition in point 2.

### V3. Intervals at three resampling units

Recompute each interval that version 2 prints, at the units `configuration`, `base_model` and `developer`.

1. Pooled economic and per-target ΔMSE(mean→k3) under ridge on G96. The configuration values must match your November item 1.
2. The same contrast on G89, where a row is a base model, at the units `base_model` and `developer`.
3. The H2(ii) drop of cell 60 on G96 and on G89. Each draw recomputes the raw and the date-adjusted first-factor share. Report the interval and P(drop ≥ 15) at each unit. The configuration interval on G96 must reproduce [−5.3, +32.7].
4. ΔMSE(mean→k3) under ridge for each of the non-economic eight and pooled over them.
5. A leave-one-developer-out jackknife of the pooled economic ΔMSE(mean→k3) under ridge on G96. Drop each developer's rows from the paired differences with no refit, and report the 21 values with their minimum and maximum.

### V4. Who is in the sample

Compare the 96 complete-case configurations with the 325 retained configurations outside them. Report release date (median and interquartile range), developer composition, the share of reasoning configurations, the share with open weights and the share with a known parameter count. Report the mean standardised score on each of the nine dense benchmarks over the rows of each group that carry it, with the row counts and the standardised mean difference. Report the per-benchmark coverage count among the 421. List the seven configurations that carry the three sparse economic benchmarks and fall outside the 96, with the benchmark each lacks. This item is descriptive, since the data permit no test of selection.

## 5. Tier B. What the narrowed claims need

### V6. Fold schemes

Run c1, c2, c4 and c5 under ridge and elastic net on G96 under three further schemes, with intervals at the three units.

1. Outer `GroupKFold(5)` by base model, with inner `GroupKFold(5)` by base model.
2. Leave-one-developer-out outer folds, 21 in number, with inner `GroupKFold(5)` by developer.
3. Twenty repetitions of the archived random scheme with `random_state` 0 to 19, under ridge only. Report the 20 pooled values with their mean, minimum and maximum.

On G89 run the second scheme only, since each of its rows is one base model.

### V7. Block distinctiveness without a retention rule

For each of the four matrices of V2, fit a one-factor ML model and form the residual matrix E = R − λλᵀ. Define T(S) as the mean of the off-diagonal entries of E within a block S of benchmarks.

1. Report T for the economic four, its rank among all 495 blocks of four benchmarks, the share of blocks with T at or above it, and the five blocks with the highest T.
2. Repeat for the economic five among all 792 blocks of five.
3. Repeat points 1 and 2 with residuals taken after removing the first principal component.
4. Bootstrap the rank share and the difference between T(economic) and the median T over blocks, at the three units.

Then derive a grouping from the data alone. Cluster the twelve benchmarks by average linkage on the distance 1 − r from the date-adjusted correlation matrix of G96, and cut the tree at 2, 3, 4 and 5 clusters. Report the adjusted Rand index of each cut against the five-group taxonomy of cell 19 and against the economic split. Under the configuration bootstrap, report at three clusters the pairwise co-clustering share, the share of draws in which the economic four form a cluster alone, and the share in which they form a cluster with Terminal-Bench Hard and no other benchmark.

### V8. Calibration by simulation

This item measures what each test can detect at the paper's sample size. It simulates score matrices with a known structure and records how often each test reaches its decision.

Take λ as the one-factor ML loadings of a reference matrix. Use two reference matrices, the raw and the date-adjusted correlation matrix of G96. Build these population matrices over the twelve benchmarks.

| Model | Covariance |
|---|---|
| M0 | Σ = λλᵀ + diag(1 − λ²) |
| M1(ρ) | Each economic benchmark j of the four takes the general loading λ_j sqrt(1 − ρ) and the group loading λ_j sqrt(ρ). Other benchmarks keep λ_j and a zero group loading. Σ = aaᵀ + ggᵀ + diag(1 − λ²) for the general vector a and the group vector g |
| M3 | Σ = ΛΦΛᵀ + Ψ from the three-factor oblimin solution on raw G96, with uniquenesses floored at 0.02 and Σ rescaled to a unit diagonal |

The parameter ρ is the share of an economic benchmark's common variance that a factor specific to the economic four carries. The eleven conditions are M0, M1 at ρ of 0.05, 0.10, 0.20, 0.30 and 0.40, and M3 with the raw reference, and M0 and M1 at ρ of 0.10, 0.20 and 0.40 with the date-adjusted reference.

For replicate r of condition c, draw 96 rows from N(0, Σ) with `default_rng(10000 c + r)`, standardise the columns and record the decisions below. Rows are independent draws, so the simulation calibrates each test under independence.

| Label | Decision |
|---|---|
| d1 | Parallel analysis retains two or more factors. Compute the thresholds once for n = 96 and p = 12 with the archived function |
| d2 | BIC selects two or more factors over k = 1 to 5 |
| d3 | The minimum average partial selects two or more |
| d4 | Held-out log-likelihood selects two or more, with one repetition seeded by r |
| d5 | In the block test of V7, at most 5% of the 495 blocks have T at or above T(economic) |
| d6 | H3 as the plan states it. d1 holds, and at the retained count some factor meets the loading rule for the economic four |
| d7 | The loading rule is met for the economic four at a forced k = 3 |
| d8 | H4 as version 2 ran it. Under ridge the pooled ΔMSE(mean→k3) has a configuration interval above zero with B = 1000, and at least three of the four per-target intervals lie above zero |
| d9 | The decision of d8 for mean→f1 |
| d10 | The decision of d8 for f1→k3 |
| d11 | The decision of d8 for mean→kpa |

Store for every replicate the selected counts, T(economic), its rank share and the pooled ΔMSE of each contrast in d8 to d11. Use 1000 replicates for d1 to d7 and the first 300 of them for d8 to d11. If d8 to d11 would take more than six hours, use 200 replicates and say so.

Return a table with one row per condition and decision, holding the rate, its Monte Carlo standard error and the replicate count. Return a second table with the mean and the 5th, 50th and 95th percentiles of every stored statistic per condition. Add one row per reference matrix with the same statistics computed on the real data, so the paper can place the observed values on the simulated curves.

### V9. Specification grid

Assemble one long table of predictive contrasts over the factorial below, under ridge and elastic net. In every cell the baseline is the `mean` of the cell's pool.

| Dimension | Levels |
|---|---|
| Representation | `kpa`, `f1`, `k2`, `k3`, `k4`, `k5` |
| Predictor pool | The other eleven benchmarks. The non-economic eight. The non-economic eight without Terminal-Bench Hard |
| Score scale | Raw. Date-adjusted inside the fold |
| Sample and fold scheme | G96 with random folds at seed 0. G96 grouped by base model. G96 leave-one-developer-out. G89 with random folds at seed 0. G89 leave-one-developer-out |

Each cell reports the pooled economic ΔMSE and the four per-target values with intervals at the three units. For the pool of eleven, report the pooled non-economic value as well. Mark each cell in a `status` column, with `plan` for the cells on G89 with `kpa`, eleven predictors, raw scores and random folds. Use `v2` for the cell on G96 with `k3`, eleven predictors, raw scores, random folds and ridge, and `post_hoc` for every other cell.

Return a summary by dimension that reports, for each level, the count of cells, the median pooled economic ΔMSE, the share of cells with a positive value, and the share whose `base_model` interval lies above zero.

## 6. Tier C. Planned checks and support

### V10. Planned check R6, taxonomy swap

Treat the economic five as the economic block. Report c1, c2, c4 and c5 under ridge and elastic net on G96 and G89, pooled over the five targets and per target, with intervals at the three units. Apply the majority rule at three of five. V2 and V7 already cover the loading rule and the block test for the five.

### V11. Planned check R5, reasoning-effort variants

Work on D409 and select every base model that has at least one row with `isReasoning` true and one with it false, for which the expected count is 77. For each, form one pair from the row with the highest `intelligenceIndex` of each kind, breaking ties by `slug`.

1. Standardise the nine benchmarks on D409 and compute, for pair m, the shift vector d_m as the reasoning row minus the other row.
2. Take λ9 as the one-factor ML loadings on the archived deduplication of D409.
3. Report the number of pairs and of developers. Report the mean shift on each benchmark with intervals from resampling base models and from resampling developers.
4. Report the cosine between the mean shift vector and λ9, with intervals at both units.
5. For each pair, report the share of its squared shift that lies along λ9, namely (d_m·u)²/‖d_m‖² with u = λ9/‖λ9‖. Give the mean and quartiles of that share.
6. Report the eigenvalue shares of the covariance matrix of the shift vectors, and the cosine between its first eigenvector and λ9.
7. For each of the three sparse economic benchmarks, report the number of pairs in which both rows carry a score, and the mean shift with no interval.

### V12. Tree learners under reduced capacity

Rerun c5 under the two tree learners on G96 with grids below the archived ones. For the random forest use a maximum depth of 1, 2 or 3 and a minimum leaf size of 8, 12 or 16 with 300 trees. For gradient boosting use a learning rate of 0.03, a maximum depth of 1 or 2, and 25, 50 or 100 trees. Report train and test RMSE on both rungs, ΔMSE with intervals at the three units, and the hyperparameters selected in each fold under the archived grid and under the reduced one.

## 7. What to return

Write everything under `v3_round1/` and change no archived file.

| File | Content |
|---|---|
| `PLAN_v3_round1.md` | Sections 3 to 7 of this brief, committed first |
| `oof_long.csv.gz` | One row per predicted score. Columns `item, grid, pool, scale, scheme, repetition, target, representation, learner, slug, base, developer, fold, y_std, y_pred` |
| `v1_contrasts.csv` to `v12_trees.csv` | One long table per item. Contrast tables carry `item, grid, pool, scale, scheme, repetition, learner, contrast, target_set, target, n_rows, n_base, n_dev, dmse, ci_lo_configuration, ci_hi_configuration, ci_lo_base_model, ci_hi_base_model, ci_lo_developer, ci_hi_developer, status` |
| `v8_sim_replicates.csv.gz`, `v8_sim_rates.csv`, `v8_sim_stats.csv` | As V8 states |
| `NUMBERS_REGISTER.csv` | One row per number that the notes quote. Columns `id, quantity, value, ci_lo, ci_hi, unit, grid, script, output_file, row_key, tier`, where `tier` is `recomputed` for a deterministic value and `statistically_reproduced` for a bootstrap or simulated one |
| `NOTES_round1.md` | For each item, one paragraph of at most 120 words that states what the numbers show, under the standards of Section 10. Every number in a paragraph appears in a returned table |
| `scripts/` | One script per item, runnable from the repository root, with the environment's package versions in `ENVIRONMENT.txt` |
| `rebuttal_nov/` | The scripts and outputs of your five November items |

Zip the folder as `v3_round1_dropA.zip` when Tier A is complete and as `v3_round1_dropB.zip` when Tiers B and C are complete.

Write no text for the paper, draw no figure and push nothing to GitHub in this round. Report a failed or surprising result exactly as it stands, and alter no locked value.
