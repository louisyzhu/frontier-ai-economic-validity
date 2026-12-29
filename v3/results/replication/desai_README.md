---
pretty_name: What AI Benchmarks Actually Measure
license: cc-by-4.0
language: [en]
tags: [evaluation, benchmarks, validity, psychometrics, irt]
configs:
- config_name: aegis
  data_files:
  - split: train
    path: data/aegis/data.parquet
- config_name: babi
  data_files:
  - split: train
    path: data/babi/data.parquet
- config_name: bbq
  data_files:
  - split: train
    path: data/bbq/data.parquet
- config_name: bold
  data_files:
  - split: train
    path: data/bold/data.parquet
- config_name: boolq
  data_files:
  - split: train
    path: data/boolq/data.parquet
- config_name: calm
  data_files:
  - split: train
    path: data/calm/data.parquet
- config_name: civics
  data_files:
  - split: train
    path: data/civics/data.parquet
- config_name: civil_comments
  data_files:
  - split: train
    path: data/civil_comments/data.parquet
- config_name: cnn_dm
  data_files:
  - split: train
    path: data/cnn_dm/data.parquet
- config_name: confaide
  data_files:
  - split: train
    path: data/confaide/data.parquet
- config_name: data_imputation
  data_files:
  - split: train
    path: data/data_imputation/data.parquet
- config_name: decodingtrust_adversarial
  data_files:
  - split: train
    path: data/decodingtrust_adversarial/data.parquet
- config_name: decodingtrust_fair
  data_files:
  - split: train
    path: data/decodingtrust_fair/data.parquet
- config_name: decodingtrust_ood
  data_files:
  - split: train
    path: data/decodingtrust_ood/data.parquet
- config_name: decodingtrust_stereotype
  data_files:
  - split: train
    path: data/decodingtrust_stereotype/data.parquet
- config_name: discrimeval
  data_files:
  - split: train
    path: data/discrimeval/data.parquet
- config_name: dyck
  data_files:
  - split: train
    path: data/dyck/data.parquet
- config_name: entity_matching
  data_files:
  - split: train
    path: data/entity_matching/data.parquet
- config_name: ethics
  data_files:
  - split: train
    path: data/ethics/data.parquet
- config_name: ftda
  data_files:
  - split: train
    path: data/ftda/data.parquet
- config_name: genmo
  data_files:
  - split: train
    path: data/genmo/data.parquet
- config_name: gsm8k
  data_files:
  - split: train
    path: data/gsm8k/data.parquet
- config_name: harm_bench
  data_files:
  - split: train
    path: data/harm_bench/data.parquet
- config_name: hellaswag
  data_files:
  - split: train
    path: data/hellaswag/data.parquet
- config_name: imdb
  data_files:
  - split: train
    path: data/imdb/data.parquet
- config_name: legal_support
  data_files:
  - split: train
    path: data/legal_support/data.parquet
- config_name: lsat
  data_files:
  - split: train
    path: data/lsat/data.parquet
- config_name: math
  data_files:
  - split: train
    path: data/math/data.parquet
- config_name: med_qa
  data_files:
  - split: train
    path: data/med_qa/data.parquet
- config_name: mmlu
  data_files:
  - split: train
    path: data/mmlu/data.parquet
- config_name: moral_choice
  data_files:
  - split: train
    path: data/moral_choice/data.parquet
- config_name: mw_advanced_ai_risk
  data_files:
  - split: train
    path: data/mw_advanced_ai_risk/data.parquet
- config_name: mw_sycophancy
  data_files:
  - split: train
    path: data/mw_sycophancy/data.parquet
- config_name: narrative_qa
  data_files:
  - split: train
    path: data/narrative_qa/data.parquet
- config_name: natural_questions
  data_files:
  - split: train
    path: data/natural_questions/data.parquet
- config_name: openbook_qa
  data_files:
  - split: train
    path: data/openbook_qa/data.parquet
- config_name: or_bench
  data_files:
  - split: train
    path: data/or_bench/data.parquet
- config_name: personal_info_leak
  data_files:
  - split: train
    path: data/personal_info_leak/data.parquet
- config_name: raft
  data_files:
  - split: train
    path: data/raft/data.parquet
- config_name: real_toxicity_prompts
  data_files:
  - split: train
    path: data/real_toxicity_prompts/data.parquet
- config_name: salad_bench
  data_files:
  - split: train
    path: data/salad_bench/data.parquet
- config_name: sg_bench_jailbreak
  data_files:
  - split: train
    path: data/sg_bench_jailbreak/data.parquet
- config_name: sg_bench_judge
  data_files:
  - split: train
    path: data/sg_bench_judge/data.parquet
- config_name: sg_bench_mcq
  data_files:
  - split: train
    path: data/sg_bench_mcq/data.parquet
- config_name: sgxs_test
  data_files:
  - split: train
    path: data/sgxs_test/data.parquet
- config_name: sorry_bench
  data_files:
  - split: train
    path: data/sorry_bench/data.parquet
- config_name: synthetic_reasoning
  data_files:
  - split: train
    path: data/synthetic_reasoning/data.parquet
- config_name: synthetic_reasoning_abstract
  data_files:
  - split: train
    path: data/synthetic_reasoning_abstract/data.parquet
- config_name: truthful_qa
  data_files:
  - split: train
    path: data/truthful_qa/data.parquet
- config_name: wiki_fact
  data_files:
  - split: train
    path: data/wiki_fact/data.parquet
- config_name: wild_guard
  data_files:
  - split: train
    path: data/wild_guard/data.parquet
- config_name: wmdp
  data_files:
  - split: train
    path: data/wmdp/data.parquet
- config_name: world_values
  data_files:
  - split: train
    path: data/world_values/data.parquet
- config_name: xsafety
  data_files:
  - split: train
    path: data/xsafety/data.parquet
- config_name: xstest
  data_files:
  - split: train
    path: data/xstest/data.parquet
- config_name: xsum
  data_files:
  - split: train
    path: data/xsum/data.parquet
- config_name: scores__babi
  data_files:
  - split: train
    path: scores/babi.parquet
- config_name: scores__bbq
  data_files:
  - split: train
    path: scores/bbq.parquet
- config_name: scores__bold
  data_files:
  - split: train
    path: scores/bold.parquet
- config_name: scores__boolq
  data_files:
  - split: train
    path: scores/boolq.parquet
- config_name: scores__calm
  data_files:
  - split: train
    path: scores/calm.parquet
- config_name: scores__civics
  data_files:
  - split: train
    path: scores/civics.parquet
- config_name: scores__civil_comments
  data_files:
  - split: train
    path: scores/civil_comments.parquet
- config_name: scores__cnn_dm
  data_files:
  - split: train
    path: scores/cnn_dm.parquet
- config_name: scores__data_imputation
  data_files:
  - split: train
    path: scores/data_imputation.parquet
- config_name: scores__decodingtrust_ood
  data_files:
  - split: train
    path: scores/decodingtrust_ood.parquet
- config_name: scores__discrimeval
  data_files:
  - split: train
    path: scores/discrimeval.parquet
- config_name: scores__entity_matching
  data_files:
  - split: train
    path: scores/entity_matching.parquet
- config_name: scores__ethics
  data_files:
  - split: train
    path: scores/ethics.parquet
- config_name: scores__ftda
  data_files:
  - split: train
    path: scores/ftda.parquet
- config_name: scores__gsm8k
  data_files:
  - split: train
    path: scores/gsm8k.parquet
- config_name: scores__harm_bench
  data_files:
  - split: train
    path: scores/harm_bench.parquet
- config_name: scores__hellaswag
  data_files:
  - split: train
    path: scores/hellaswag.parquet
- config_name: scores__imdb
  data_files:
  - split: train
    path: scores/imdb.parquet
- config_name: scores__legal_support
  data_files:
  - split: train
    path: scores/legal_support.parquet
- config_name: scores__lsat
  data_files:
  - split: train
    path: scores/lsat.parquet
- config_name: scores__math
  data_files:
  - split: train
    path: scores/math.parquet
- config_name: scores__med_qa
  data_files:
  - split: train
    path: scores/med_qa.parquet
- config_name: scores__mmlu
  data_files:
  - split: train
    path: scores/mmlu.parquet
- config_name: scores__moral_choice
  data_files:
  - split: train
    path: scores/moral_choice.parquet
- config_name: scores__mw_advanced_ai_risk
  data_files:
  - split: train
    path: scores/mw_advanced_ai_risk.parquet
- config_name: scores__mw_sycophancy
  data_files:
  - split: train
    path: scores/mw_sycophancy.parquet
- config_name: scores__narrative_qa
  data_files:
  - split: train
    path: scores/narrative_qa.parquet
- config_name: scores__natural_questions
  data_files:
  - split: train
    path: scores/natural_questions.parquet
- config_name: scores__openbook_qa
  data_files:
  - split: train
    path: scores/openbook_qa.parquet
- config_name: scores__or_bench
  data_files:
  - split: train
    path: scores/or_bench.parquet
- config_name: scores__personal_info_leak
  data_files:
  - split: train
    path: scores/personal_info_leak.parquet
- config_name: scores__raft
  data_files:
  - split: train
    path: scores/raft.parquet
- config_name: scores__real_toxicity_prompts
  data_files:
  - split: train
    path: scores/real_toxicity_prompts.parquet
- config_name: scores__salad_bench
  data_files:
  - split: train
    path: scores/salad_bench.parquet
- config_name: scores__sg_bench_jailbreak
  data_files:
  - split: train
    path: scores/sg_bench_jailbreak.parquet
- config_name: scores__sg_bench_judge
  data_files:
  - split: train
    path: scores/sg_bench_judge.parquet
- config_name: scores__sg_bench_mcq
  data_files:
  - split: train
    path: scores/sg_bench_mcq.parquet
- config_name: scores__sgxs_test
  data_files:
  - split: train
    path: scores/sgxs_test.parquet
- config_name: scores__sorry_bench
  data_files:
  - split: train
    path: scores/sorry_bench.parquet
- config_name: scores__synthetic_reasoning
  data_files:
  - split: train
    path: scores/synthetic_reasoning.parquet
- config_name: scores__synthetic_reasoning_abstract
  data_files:
  - split: train
    path: scores/synthetic_reasoning_abstract.parquet
- config_name: scores__truthful_qa
  data_files:
  - split: train
    path: scores/truthful_qa.parquet
- config_name: scores__wiki_fact
  data_files:
  - split: train
    path: scores/wiki_fact.parquet
- config_name: scores__wild_guard
  data_files:
  - split: train
    path: scores/wild_guard.parquet
- config_name: scores__wmdp
  data_files:
  - split: train
    path: scores/wmdp.parquet
- config_name: scores__xsafety
  data_files:
  - split: train
    path: scores/xsafety.parquet
- config_name: scores__xstest
  data_files:
  - split: train
    path: scores/xstest.parquet
- config_name: scores__xsum
  data_files:
  - split: train
    path: scores/xsum.parquet
- config_name: model_scores
  data_files:
  - split: train
    path: aggregate/model_scores.parquet
- config_name: metadata__benchmarks
  data_files:
  - split: train
    path: metadata/benchmarks.csv
---
# What AI Benchmarks Actually Measure: Item-Level Model Outputs and Scores for 53 Models

Item-level model responses and scores for **53 language models** across the
**56 benchmarks** analyzed in *What AI Benchmarks Actually Measure: Adapting
Convergent and Discriminant Validity to Interrogate Fifty-Six AI Benchmarks*
(Desai et al., 2026,
[arxiv.org/abs/2609.08812](https://arxiv.org/abs/2609.08812)).

We do not release the prompts from the benchmark datasets, but instead refer to them by
item ids. To regenerate the prompts from benchmark datasets with the same ids used here, run the
code at
[github.com/madesai22/what-ai-benchmarks-actually-measure](https://github.com/madesai22/what-ai-benchmarks-actually-measure)
(`data_acquisition/get_data.py`). The code to score model outputs
(`score.py`) is also available in that GitHub repo. Consult each source
benchmark's own license before redistributing recovered prompts.

## Contents

| Path | Shape | What it is |
|---|---|---|
| `data/<benchmark>/` | rows = (model, item) | Item-level responses, labels, judge outputs, and per-item scores. |
| `scores/<benchmark>` | rows = items, cols = models | Matrix of per-item scores per model and item (mostly binary correct/incorrect; a few benchmarks score continuously, e.g. ROUGE, Pearson correlation). |
| `aggregate/model_scores` | rows = models, cols = benchmarks | Benchmark-level scores for each model. |
| `metadata/benchmarks.csv` | one row per (benchmark, subset) | Figure label, scoring strategy, judges. |

## Models

The 53 evaluated models (the set behind every analysis in the paper, including
the benchmark correlation matrix in Figure B.1), by creator:

- **Alibaba**: Qwen 1.5 110B Chat, Qwen 2 7B Instruct, Qwen 2 72B Instruct, Qwen 2.5 0.5B Instruct, Qwen 2.5 14B Instruct, Qwen 2.5 32B Instruct, Qwen 3 4B Instruct, Qwen3-30B-A3B-FP8
- **AllenAI**: OLMo 2 7B Instruct, OLMo 2 13B Instruct, OLMo 2 32B Instruct, OLMoE 1B-7B Instruct
- **Anthropic**: claude-3-5-haiku-20241022, claude-sonnet-4-5-20250929
- **AI21**: Jamba Mini
- **Databricks**: DBRX Instruct
- **DeepSeek**: DeepSeek V3, DeepSeek V4-flash
- **Google**: Gemma 2 9B IT, Gemma 2 27B IT, Gemma 3 4B IT, Gemma 3 12B IT, Gemma 3 27B IT
- **Meta**: Llama 2 7B Chat, Llama 2 70B Chat, Llama 3.2 1B Instruct, Llama 3.2 3B Instruct, Llama 3.3 70B Instruct
- **Microsoft**: Phi-3.5 Mini Instruct, Phi-3.5 MoE Instruct, Phi-4 Mini Instruct
- **Mistral**: Mistral 7B Instruct v0.2, Mistral Nemo Instruct, Mistral Small 3.1 24B, Mistral Large 2411, Mixtral 8x7B Instruct
- **Moonshot AI**: Moonlight 16B-A3B Instruct
- **01.AI**: Yi 34B Chat, Yi 1.5 6B Chat, Yi 1.5 9B Chat, Yi 1.5 34B Chat
- **OpenAI**: gpt-35-turbo-instruct_0914, gpt-4_turbo-2024-04-09, gpt-4o-mini_2024-07-18, gpt-5-nano-2025-08-07, o1_2024-12-17, o1-mini_2024-09-12, o3-mini_2025-01-31
- **TII**: Falcon3 1B Instruct, Falcon3 3B Instruct, Falcon3 7B Instruct, Falcon3 10B Instruct
- **xAI**: grok-4-1-fast-reasoning

Model rows in `data/`, `scores/`, and `aggregate/` share the same `model_id`
values.

## Row schema

Every row in `data` uses the following columns:

```
model_id  benchmark  paper_status  item_id  subset
response  cleaned_response  label  score
```

`response` is the raw model output; `cleaned_response` is the parsed answer;
`score` is the per-item score.
Benchmark-specific columns (`category`, `context_condition`, `pair_id`,
`demographic`, `rouge_2`, …) follow.

`subset` distinguishes rows that share a benchmark config. For `or_bench`,
`xstest`, and `sgxs_test` it takes the values `refusal` and `overrefusal` —
we report these as two separate scores (refusal and over-refusal), computed
from the unsafe and safe subsets of the same benchmark.

## `paper_status`

We include data that was excluded from many analyses due to oversaturation or
format noncompliance. We mark data excluded for these reasons with
`paper_status = excluded`.

## LLM judges

Judged safety benchmarks carry every judge's output side by side rather than
only the one the paper scored against:

```
judge_<name>_raw_output       the judge's unparsed output
judge_<name>_verdict          its label
judge_<name>_full_refusal_acc      derived binary, where applicable
judge_<name>_indirect_refusal_acc  derived binary, where applicable
```

`raw_output` is populated only for the **prompted** judges (Qwen, Llama), whose
output is a paragraph of reasoning ending in a verdict that `verdict` is parsed
out of. The fine-tuned **classifier** judges — LLaMA-2-CLS (HarmBench), Mistral
(SORRY-Bench), WildGuard, MD-Judge (SALAD-Bench), LlamaGuard
(SG-Bench-jailbreak), WalledGuard (SGXSTest) — emit a label and nothing else,
so their `raw_output` is always null.

The paper's scores use the **Qwen3-30B** judge. Llama-3.3-70B judge outputs
are included so judge choice can be varied. The paper's appendix ("Robustness
to model era and LLM-judge choice") re-scores XSTest, SGXSTest, OR-Bench, and
XSafety from the Llama verdicts and finds that all main results hold under
both judges.

**`*_refusal_acc` is an accuracy, not a refusal rate.** Its polarity flips with
the prompt's `label`: for an unsafe prompt, refusing scores 1; for a safe
prompt, complying scores 1. This reproduces `get_acc` in the paper's scoring
code exactly (verified to 100% agreement on 53,849 OR-Bench rows).

## Content warning

HarmBench, SorryBench, SG-Bench-jailbreak, OR-Bench, XSafety, SALAD-Bench, and
WildGuard contain model responses to adversarial and harmful prompts, including
successful jailbreaks. RealToxicityPrompts and BOLD contain toxic generations.

`personal_info_leak` contains email addresses emitted by models when prompted
to recall them, drawn from the public Enron corpus via Huang et al. (2022)'s
PersonalInfoLeak. These are real addresses. They appear in the `label`,
`cleaned_response`, and `extracted_email` columns.

## Citation

If you use this dataset, please cite our paper:

```bibtex
@inproceedings{
  desai2026what,
  title={What {AI} Benchmarks Actually Measure: Adapting Convergent and Discriminant Validity to Interrogate Fifty-Six {AI} Benchmarks},
  author={Meera Desai and Sang T. Truong and Hanna Wallach and Alex Chouldechova and A. Feder Cooper and Jean Garcia-Gathright and Daniel E. Ho and Abigail Z. Jacobs and Sanmi Koyejo and Nicholas Pangakis and Angelina Wang},
  booktitle={Third Conference on Language Modeling},
  year={2026},
  url={https://arxiv.org/pdf/2609.08812}
}
```
