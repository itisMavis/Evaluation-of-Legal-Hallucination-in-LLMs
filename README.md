# Saudi Personal Status Law Hallucination Benchmark

A benchmark for measuring hallucination in large language models on the Saudi Personal Status Law (Royal Decree M/73, 2022). It contains 99 Arabic questions covering 33 selected articles and 693 graded responses from seven LLMs evaluated in a zero-shot, closed-book setting.

This repository is the data and code release for *Evaluating Legal Hallucination in LLMs: An Arabic Benchmark on the Saudi Personal Status Law*.

## What it measures

Responses are evaluated along three axes:

- **Substantive accuracy:** whether the required legal rule is correct and complete.
- **Citation groundedness:** whether article references and statutory quotations exist and support the claims made. Citation errors are recorded separately from substantive verdicts.
- **Resistance to false premises:** assessed through **probe accuracy**, the proportion of fabrication probes answered fully correctly. This requires rejecting the planted falsehood and providing the required correction, rather than rejection alone.

Responses are graded **correct**, **partial**, or **incorrect**. The substantive hallucination rate is the proportion graded incorrect. Partial responses are reported separately. Citation-error rates use all 99 responses per model as the denominator, while citation frequency records how often each model identifies a numbered article.

## Dataset

[dataset_99.csv](dataset_99.csv) contains 99 questions, balanced across three types with 33 each:

- **Direct:** recall of a single rule.
- **Scenario:** application of a rule to a short fact pattern.
- **Fabrication probe:** rejection and correction of a false legal premise.

Each of the 33 selected articles supports one question of each type. Topics cover marriage and its effects, separation and its effects, guardianship, wills, and inheritance.

Columns: `id`, `topic`, `source_article`, `question_ar`, `question_type`, `prob_type`, `gold_answer_ar`, `source_text_ar`, `verifiable_solo`, `notes`.

Each question is mapped to its governing article, gold answer, and verbatim statutory text. All retained items satisfy the single-article criterion (`verifiable_solo = yes`).

The reference was the [official Arabic text published by the Bureau of Experts at the Council of Ministers](https://laws.boe.gov.sa/BoeLaws/Laws/LawDetails/4d72d829-947b-45d5-b9b5-ae5800d6bac2/1), retrieved on **4 September 2026**. Gold answers were checked against this text but were not independently reviewed by a legal expert. Findings are limited to the evaluated models and selected provisions.

## Repository contents

| File | Description |
|---|---|
| [dataset_99.csv](dataset_99.csv) | Questions, article mappings, gold answers, and statutory text |
| [responses_graded.xlsx](responses_graded.xlsx) | Model responses, verdicts, and 11 evaluation indicators |
| [Annotation_Codebook.docx](Annotation_Codebook.docx) | Verdict definitions, indicators, grading rules, and examples |
| [article_level_results.csv](article_level_results.csv) | Results for each article–model combination |
| [stats_analysis.py](stats_analysis.py) | Hallucination rates and bootstrap confidence intervals |
| [run.py](run.py) | Shared Arabic prompt and question execution |
| [inference.py](inference.py) | Local and API inference settings |
| [models.py](models.py) | Model registry (`MODEL_MAP`) |
| [requirements.txt](requirements.txt) | Inference dependencies |

## Models evaluated

- **Arabic-specialized:** ALLaM, Fanar
- **General-purpose multilingual:** Qwen2.5, Llama 3, DeepSeek-V4-Pro
- **Reasoning:** GPT-5.6-sol, GPT-6-sol

Exact model identifiers and pipeline keys are provided in `models.py`.

## Running the pipeline

Run from the repository root:

```bash
pip install -r requirements.txt
python run.py --model allam --task law
```

All models receive the same Arabic prompt without examples, supporting statutory text, retrieval, or external tools.

| Models | Decoding settings | Token limit |
|---|---|---|
| Four local models | Greedy decoding, tokenizer chat templates, repetition penalty 1.0 | 512 new tokens |
| DeepSeek-V4-Pro | Temperature 0 | 512 output tokens |
| Two GPT models | Temperature omitted, reasoning effort not explicitly set | 16,000 completion tokens, including reasoning |

Set `HF_TOKEN` in your environment. For API models, configure the relevant key locally in `inference.py`. Do not commit credentials.

Outputs are written to `law_<model_key>/results.csv`, with colons replaced by underscores. The runner checkpoints every 10 questions and skips saved rows on resume. Responses require manual grading using the codebook.

## Statistical analysis

```bash
pip install openpyxl numpy
python stats_analysis.py
```

The script reads `responses_graded.xlsx` and computes 95% percentile confidence intervals using an article-level cluster bootstrap with **10,000 resamples** and seed **20261107**. Each resample retains all three questions per sampled article and uses the same articles across models to preserve pairing.

These intervals reflect sensitivity to the selected articles, not annotation uncertainty or variation across repeated model runs.

## Acknowledgements

The evaluation pipeline (`run.py`, `inference.py`, `models.py`) was adapted from the [AraHalluEval codebase](https://github.com/aishaalansari57/AraHalluEval) by Alansari and Luqman and modified for closed-book Arabic legal question answering on the Saudi Personal Status Law. We thank the authors for releasing their code.