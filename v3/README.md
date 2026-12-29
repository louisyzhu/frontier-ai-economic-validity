# Version 3: how the scale of benchmark scores shapes what a leaderboard appears to measure

This folder holds the code, the results and the source of version 3 of *One Capability or Many?* (arXiv:2608.29420). The first analysis stays in the folders above it. Version 3 reads the same stored snapshot, `data/processed/aa_analysis_models.csv`, and writes nothing outside `v3/`.

## Check your own table of scores

`tools/scale_check.py` runs the two checks of the paper on any CSV with one row per model and one column per benchmark. It needs numpy, pandas and scipy.

```
python v3/tools/scale_check.py scores.csv --id model_name
```

The first check asks whether the second dimension is the same one on ranks. It compares the weights of the benchmarks on the second dimension of the reported scores with those on ranks and needs a congruence of at least 0.85. The second check asks whether this dimension is larger than one ability would leave. It compares the second eigenvalue with simulated tables that have one ability and keep the scores of each benchmark, on the reported scale and on ranks.

A second dimension that passes both checks is *established*. Otherwise it is *not established*, which does not mean that it is absent. An established dimension can still come from two closely related benchmarks, so look at the weights before you read it as an ability. The checks often miss a second ability that ranks the models much as the first does. The script therefore also prints the misfit of one factor, which is more sensitive, together with the curve share and the weights of every benchmark.

## Contents

| Folder or file | Content |
|---|---|
| `results/PLAN_v3_round1.md` | List of post hoc analyses, stored under a hash before the first of them ran |
| `results/PLAN_replication.md` | Prediction and decision rule for the further score tables, with four dated changes |
| `results/*.csv`, `*.csv.gz` | Every result table, every held-out prediction and every simulated table that was kept |
| `results/NUMBERS_REGISTER.csv` | Every number printed in the paper, with its file, row and script |
| `results/CLAIMS_CHECK.csv` | Claims of the paper that use words such as "every" or "none", tested against the numbers |
| `results/replication/` | Sources, licences and hashes of the further score tables |
| `results/verify/` | A second implementation, written without access to our scripts |
| `scripts/` | All scripts. `scripts/figures/` draws the figures |
| `paper/` | LaTeX source of the paper. `main.tex` is the main file |
| `MANIFEST.sha256` | Hash of every file in this folder |

The scripts and result tables were written before the wording of the paper was settled. Where they say *axis*, the paper says *dimension*, and where they say *parabola*, it says *curve share*. *Reference* and *one-dimension simulations* mean the one-ability simulations, *mean* or *mean index* is the average, *f1* is the one-factor score, *k3* stands for three factor scores and *raw*, among the predictors, for all eleven scores. *G96* is the sample of 96 configurations, *Gc* the 85 models with one row each, *G89* the 89 rows of the first analysis and *D409* the wider table. A *base model* is what the paper calls a model.

## Environment

Python 3.13 with the versions in `requirements.txt`. The scripts set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1, because more threads slow the small matrix fits down. The figures use the TeX Gyre Heros font.

## Running it

Run the scripts from any folder. `scripts/v3paths.py` names all paths relative to the repository.

From the result tables to the paper, in about a minute:

```
python v3/scripts/make_numbers.py      # numbers_all.csv, one row per number
python v3/scripts/make_tables.py       # paper/tables/*.tex
python v3/scripts/build_register.py    # paper/numbers.tex, NUMBERS_REGISTER.csv, CLAIMS_CHECK.csv
```

From the snapshot to the result tables. Each script says at its top what it computes and which files it writes.

| Order | Scripts | Subject |
|---|---|---|
| 1 | `v1_contrasts`, `job_trees`, `v1_merge_trees`, `v2_factor_count`, `v3_v4`, `v6_v10`, `v7_v11`, `job_v9_grid`, `job_v8_sim` | The written list of post hoc analyses |
| 2 | `v2_multistart`, `heywood_audit`, `machinery_checks`, `archived_checks`, `unplanned_followups`, `job_trees_extra`, `verify_compare` | Checks of the code and descriptive additions |
| 3 | `u5_transforms`, `u5_block_scale`, `u5_shape`, `u5_date`, `u5_all_scores`, `u9_bent_index` | The four scales |
| 4 | `u6_block_calibration`, `u6b_block_observed_marginals`, `u7_marginal_sim`, `u7_second_axis`, `u7_normal_reference`, `u13_calendar_reference`, `u15_reference_variants` | What one ability produces |
| 5 | `u19_two_abilities`, `u23/run_fits` (run with the arguments `8 1000`) | What two abilities produce, and processes fitted to the data |
| 6 | `u8_replication`, `u9_bent_replication`, `u11_second_on_first`, `u18_replication_reference` | The further score tables |
| 7 | `u14_battery_and_rules`, `u16_base_models`, `u17_plan_unit_scales`, `u20_trees_repaired_rows`, `u21_rotation_and_bounds` | Single benchmarks, corrected rows for models, rotation |
| 8 | `bigB_all`, `v1_bigB`, `bigb`, `u10_scale_difference`, `u12_parabola_scales` | Intervals and differences between scales |
| 9 | `u23/save_fits`, then `u24_small_additions`, `u25_rule_statistics`, `u26_residual_pairs`, `u27_checks_known_processes`, `u28_block_ranks`, `u29_helm_reasoning_factor`, `u30_second_and_third_dimension`, `u31_false_alarms_and_pairs`, `u32_related_pairs`, `u33_open_llm_leaderboard`, `u34_h4_seeds`, `u35_sources_of_misfit`, `u36_fit_of_one_factor`, `u37_columns_that_repeat_others`, `u38_easier_versions`, `u39_largest_common_variance` | The comparison with ranks, the two checks and the reasoning factor |
| 10 | `fig_data`, then `scripts/figures/*.py` | Figures |

The longest jobs are `job_v8_sim` and `job_trees`, which take more than an hour on two cores. `u23/run_fits` comes next. Most of the others run in minutes. `u25_rule_statistics` compiles `scripts/csrc/u25.c` with gcc when it first runs. The scripts that read the further score tables need the two files that we may not redistribute (`results/replication/SOURCES.md`).

## Three kinds of number

*Recomputed* numbers are the same on every run. *Statistically reproduced* numbers depend on random draws and agree across seeds within the error of the simulation. *Carried-over* numbers come from the first analysis and were not computed again. The register gives the kind of each.
