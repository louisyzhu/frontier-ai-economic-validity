# Plan for the external replication (unplanned item U8)

Written on 28 December 2026, before any of the replication data sets was opened. The finding to be replicated was obtained on the Artificial Analysis snapshot (96 configurations, twelve benchmarks), so this is a test of a stated prediction on new data and no part of the July 2026 plan or of PLAN_v3_round1.md.

## The finding

On the scale the leaderboard reports, the second principal axis of the correlation matrix orders the benchmarks by the skewness of their score distributions (absolute Pearson correlation 0.89 over twelve benchmarks). On normal scores of ranks the alignment is weaker (0.39). Samples with one latent dimension and the observed score distributions show the same alignment on the reported scale.

## Data sets, fixed before opening

1. D409. The Artificial Analysis configurations complete on the nine densely covered benchmarks (same operator, larger sample, no economic column except tau2-Bench).
2. OLL2. The Open LLM Leaderboard, version 2, public results table on Hugging Face (`open-llm-leaderboard/contents`), six benchmarks (IFEval, BBH, MATH level 5, GPQA, MUSR, MMLU-PRO), raw accuracy columns, all models with six scores. Duplicated rows (same six scores) are dropped.
3. DESAI. The benchmark-level scores released with Desai et al. (2026) on Hugging Face (`madesai/what-ai-benchmarks-actually-measure`), complete cases over models. Benchmarks with zero variance are dropped. If the release holds no benchmark-level table, benchmark scores are computed as item means.

A data set that cannot be opened, or that yields fewer than five benchmarks or fewer than thirty complete models, is reported as unavailable.

## Statistics, all computed exactly as on the main grid

- a_rep: absolute Pearson correlation between the second eigenvector of the Pearson correlation matrix and the skewness of the benchmarks, reported scale.
- a_nor: the same eigenvector statistic on normal scores of ranks, against the same skewness values.
- p_rep, p_nor: permutation p of a_rep and a_nor over the assignment of skewness values to benchmarks (100,000 permutations, or all permutations when there are eight benchmarks or fewer).
- Second eigenvalue on both scales.
- BIC count of maximum-likelihood factors on both scales where the number of models is at least five times the number of benchmarks.
- One-dimension reference: 1,000 samples with one latent normal dimension whose loadings are the one-factor loadings of the normal scores, each benchmark given its observed scores in the rank order of its latent column. For each sample a_rep and the second eigenvalue on the reported scale.

## Prediction and decision rule

The finding replicates on a data set if all three hold.
(i) p_rep is at most 0.05.
(ii) a_nor is smaller than a_rep.
(iii) a_rep lies between the 5th and the 95th percentile of the one-dimension reference, or above its 5th percentile when the reference sits near one.

It fails on a data set if (i) or (ii) fails. If only (iii) fails, the alignment exists and one latent dimension with the observed distributions does not account for it, and we say so. With six benchmarks the smallest attainable permutation p is about 0.003 for a two-sided statistic, so the test on OLL2 has little power for moderate alignments, and a failure there is weak evidence.

All three outcomes are reported in the paper whatever they are.

## Amendment, same day, before any statistic was computed

A fourth data set, EPOCH, is added: the public benchmark table behind Epoch AI's capabilities index (`epoch.ai/data/eci_benchmarks.csv`), an independent operator covering frontier models. Its header and first twenty rows were seen while checking that the address works, so its format was known when this rule was written and no statistic had been computed. Selection rule: one row per model and benchmark (the highest score where a model has several); benchmarks scored on at least sixty models; then, while the number of models complete on every remaining benchmark is below fifty and more than six benchmarks remain, drop the benchmark whose removal adds the most complete models (ties by fewer scored models). The remaining complete cases are analysed as they stand.

## Second amendment, same day, before any statistic was computed on any of the five data sets

A fifth data set, HELM, is added: the matrix of 29 language models by 27 tasks that Burnell et al. (2023) factor-analysed, from their public repository (`RyanBurnell/revealing-LLM-capabilities`). The paper, including its loadings and factor scores, was read before this rule was written. It extracts three factors, one of them labelled reasoning, from Pearson correlations of the scores as reported. Rule: use the scores as the authors analysed them, with every task oriented so that a higher score is better; keep tasks scored on all 29 models for the primary analysis, and report a second analysis of all 27 tasks with each missing cell set to the task's median. The same three-part decision rule applies. With 29 models and up to 27 tasks no maximum-likelihood factor count is attempted.

For data sets with fewer than five times as many models as benchmarks, the one-factor loadings that define the reference samples come from an iterated principal-axis fit of one factor to the correlation matrix of normal scores. The same fit is run on the main grid as a check against its maximum-likelihood loadings.

## Third amendment, same day, before any statistic was computed

Formats, column names and missingness of the five tables have now been read, and no statistic has been computed. Two details that the rules above left open are fixed here.

- Orientation. Some released benchmark scores have no agreed good direction (several bias measures in DESAI). On every data set each benchmark is oriented so that it correlates positively with the first principal component of the correlation matrix, and skewness is computed after orientation.
- DESAI holds 58 benchmark-level columns for 53 models, several of which are subsets or averages of one another. The primary analysis uses every column that is complete over the models, as the plan states. A second analysis keeps the benchmarks whose name marks an accuracy-type capability test and drops sub-scores, averages, bias, refusal and safety columns: civil_comments, cnn_dm, data_imputation, entity_matching, ethics_hard, gsm8k, hellaswag, legal_support, lsat, math, med_qa, mmlu, narrative_qa, natural_questions, openbook_qa, raft, synthetic_reasoning_natural, truthful_qa, wmdp, xsum. The list was written from the column names alone.

## Fourth amendment, 28 December 2026, after the axis results and before the statistic below was computed

A second statistic is added on the same data sets. For every benchmark, the average of the standardised other benchmarks predicts it out of fold (five folds, seed 0) through a straight line and through an increasing step function (isotonic regression). On the main grid the step function raises the mean out-of-fold R-squared of the eight non-economic benchmarks on the reported scale and changes nothing on normal scores. Prediction: bending the average raises the mean out-of-fold R-squared on the reported scale where the second axis follows skewness (AA-409, Epoch, HELM) and does not where it does not (Open LLM Leaderboard v2, Desai et al.), and on normal scores it helps nowhere. HELM has 29 models and Epoch 50, so a step function is estimated from about 23 and 40 points there and a failure on those two is weak evidence.
