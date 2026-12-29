# One Capability or Many? How the Scale of Benchmark Scores Shapes What AI Leaderboards Appear to Measure

**Louis Yiven Zhu** · University of Oxford

Code, data and results of the paper [arXiv:2608.29420](https://arxiv.org/abs/2608.29420). **Version 3 of the paper lives in [`v3/`](v3/).** The other folders hold versions 1 and 2, and version 3 reads their stored snapshot of the leaderboard.

## What version 3 finds

- What a leaderboard appears to measure beyond its first dimension can depend on the scale of its scores. Easy and hard benchmarks that rank the models alike still relate along a curve, and factor analysis can count this curve as a second dimension.
- On the Artificial Analysis leaderboard, the curve explains 74% of the second dimension of the reported scores and 8% on ranks.
- In simulations, one ability can leave such a curve, and so can two. The curve is evidence for neither.
- In the scores of Burnell et al. (2023), the factor that the authors read as reasoning breaks up on ranks.
- Economic benchmarks overlap slightly but show no dimension of their own on any scale.
- Two checks ask whether a second dimension is the same on ranks and larger than one ability would leave. Two of six score tables pass both, and none of the three from current leaderboards does. The checks often miss a second ability in small tables, so a failure leaves the question open.

## Check your own table of scores

The script needs numpy, pandas and scipy, and it takes any CSV with one row per model and one column per benchmark.

```
python v3/tools/scale_check.py scores.csv --id model_name
```

[`v3/README.md`](v3/README.md) explains the output and says how to rebuild every number and table of the paper.

## What is where

| Folder or file | Content |
|---|---|
| `v3/` | Scripts, results, figures and LaTeX source of version 3 |
| `data/raw/` | The page of the leaderboard as captured on 6 July 2026, and the list of notable models of Epoch AI, each with its hash |
| `data/processed/` | The analysis table made from the page, and the result tables of versions 1 and 2 |
| `notebook/`, `figures/`, `paper/`, `PHASE1_REPORT.md` to `PHASE3_REPORT.md` | Versions 1 and 2 |
| `README_v2.md` | The front page of this repository for version 2 |

## Versions

| Version | Title | Status |
|---|---|---|
| 3 | How the Scale of Benchmark Scores Shapes What AI Leaderboards Appear to Measure | Current |
| 2 (25 September 2026) | Structural and Predictive Tests of Benchmark Validity Disagree About Economic Benchmarks for Frontier AI | Superseded |

Version 3 withdraws the main reading of version 2, namely that two tests disagree about the economic benchmarks. Appendix Q of the paper lists eight errors of version 2, eight claims that we withdraw and what was added. Statements about the hypotheses in the reports and in the notebook of versions 1 and 2 describe those versions.

## Licence and attribution

**Code**, which means the notebook and all scripts, is under the MIT licence ([`LICENSE`](LICENSE)). **Derived data**, which means `data/processed/`, `data/raw/aa_models_raw_parsed.csv` and the result tables in `v3/results/`, is under CC BY 4.0 ([`LICENSE-DATA`](LICENSE-DATA)).

The source snapshots in `data/raw/` keep the terms of their sources. `epoch_notable_ai_models_snapshot.csv` comes from Epoch AI, *Notable AI Models*, under CC BY 4.0. `aa_leaderboards_models_snapshot.html` is a dated copy of the models leaderboard of Artificial Analysis under the terms of that site, kept so that the results can be verified. All scores derived from it originate with Artificial Analysis. `v3/results/replication/SOURCES.md` gives the source and the licence of each further score table. None of these sources endorses this work or its conclusions.

## How to cite

```bibtex
@misc{zhu2026onecapability,
  author = {Zhu, Louis Yiven},
  title  = {One Capability or Many? How the Scale of Benchmark Scores Shapes What AI Leaderboards Appear to Measure},
  year   = {2026},
  eprint = {2608.29420},
  archivePrefix = {arXiv},
  note   = {Version 3},
  url    = {https://arxiv.org/abs/2608.29420}
}
```

A separate package of the same author, [benchprobe v0.1.0](https://github.com/louisyzhu/benchprobe) ([doi 10.5281/zenodo.22705351](https://doi.org/10.5281/zenodo.22705351)), recomputes twelve result tables of version 2 from the same snapshot. It does not cover version 3.
