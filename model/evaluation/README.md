# Evaluation

Zero-shot baseline for Qwen3-1.7B, final test of the tuned model and data quality checks.

## Contents

| File | Purpose |
| --- | --- |
| `baseline_qwen3.ipynb` | Notebook for Kaggle or Colab. Rebuilds the dataset from the pinned Hugging Face files, evaluates the untouched model on a fixed validation sample, and compares it with rule-based baselines. |
| `final_test.ipynb` | Final evaluation on the test split. Runs the untuned model, the untuned model with the allowed labels, the tuned model and the rule-based baselines on the same sample, and the three resume tasks on test profiles. |
| `thinking_comparison.ipynb` | Comparison of the untuned and the tuned model in the direct mode and in the thinking mode of Qwen3, on the same validation prompts. |
| `check_template.py` | Verifies that every training text starts with the exact inference prompt of the Qwen3 chat template. |
| `audit_*.py` | Read-only dataset checks. Results are written to `../data/manifests/audit/`. See `../data/REBUILD_REPORT.md`. |

## Baseline notebook

Environment: Kaggle or Google Colab with one GPU (T4 or P100 class) and internet access for the Hugging Face downloads. The notebook builds the dataset itself and verifies it with SHA-256 hashes against `../data/manifests/processed_hashes.json`.

On a two-GPU Kaggle runtime the model is placed on the first GPU only. The notebook stops at the load cell if no GPU is available. Outputs are written to `/kaggle/working` on Kaggle and `/content` on Colab, and downloaded automatically on Colab.

Sections:

1. Dataset build (copies of `scripts/common.py`, `prepare.py`, `split.py`)
2. Scorer with a self test on the real validation answers
3. Fixed sample and rule-based baselines
4. Generation with the base model, plus a variant that lists the allowed labels in the prompt
5. Scoring and comparison

Outputs, stored in `result/baseline/` (`predictions/` and `scores/`):

| File | Content |
| --- | --- |
| `base_validation.jsonl` | One record per answer: task, prompt, reference, prediction, `cut_off` flag |
| `base_validation_with_labels.jsonl` | Same for the label-list variant (skill area and main skill) |
| `base_validation_scores.json` | Scores of the model, the variant and the baselines, cut-off share, token limits, sample settings |

## Results

Validation sample of 200 examples per task (`career_qa` has 194), seed 13. Raw predictions are in `result/baseline/predictions/` and all scores in `result/baseline/scores/`.

| Task | Metric | Best rule-based baseline | Qwen3-1.7B | Qwen3-1.7B with labels in prompt |
| --- | --- | --- | --- | --- |
| `resume_job_matching` | accuracy, 3 labels | 0.580 | 0.455 | n/a |
| `resume_job_matching` | fit versus no-fit accuracy | 0.695 | 0.670 | n/a |
| `skill_extraction` | phrase F1 | 0.225 | 0.324 | n/a |
| `job_to_skills` | exact main skill | 0.381 | 0.000 | 0.619 |
| `resume_to_skill_area` | exact main skill | 0.440 | 0.020 | 0.635 |
| `resume_to_profile` | exact whole answer | 0.000 | 0.655 | n/a |

Share of answers cut off at the token limit: 0.923 for `career_qa`, below 0.03 for every other task. Open answers in `career_qa` are on average 6.7 times longer than the reference.

## Metrics

| Task | Metrics |
| --- | --- |
| `resume_job_matching` | accuracy over 3 labels (`strong_fit` merged into `medium_fit`), fit versus no-fit accuracy |
| `skill_extraction` | micro precision, recall and F1 over normalised phrases, exact match per example |
| `job_to_skills` | F1 for skill lists, exact main skill for title and main skill answers |
| `resume_to_skill_area` | exact main skill, experience years within one year |
| `resume_to_profile` | F1 for job titles, skills and education |
| `career_qa` | answer length ratio and a manual review sample of 30 answers |

Baselines use no model: majority label, TF-IDF similarity, phrase lexicon, keyword guess and a copy rule.

## Evaluation protocol

* Base model and fine-tuned model use the same split, sample size and seed.
* Validation is used during development. The test split is evaluated once at the end.
* Each task is reported separately.
* `strong_fit` has too few validation examples for a separate score, so matching is reported over three labels.
* The share of answers cut off by the generation limit is reported next to every score.
* Skill-area and main-skill answers use a label set from the training data. They are reported without and with the label list in the prompt.

## Final test

The test split is evaluated once with `final_test.ipynb`. The procedure is fixed before the run and matches the validation baseline.

| Item | Setting |
| --- | --- |
| Sample | 200 examples per task from the test split, seed 13 (`career_qa` has 160) |
| Systems | untuned Qwen3-1.7B, untuned with the allowed labels in the prompt, tuned with the adapter of `../training/result/full/adapter/`, rule-based baselines |
| Metrics | those of the validation baseline, listed under Metrics |
| Resume tasks | 60 test profiles that were not used for training data, checked with the rules of the training notebook: length, layout, first person, filler, capital-letter lines, invented facts |
| Fixed beforehand | sample size, seed, metrics, decoding (greedy, same token limits), adapter fingerprint |

The adapter is identified by the SHA-256 fingerprint of `adapter_model.safetensors` (`7af3a6c4...5a42`), which the notebook verifies before use. Results are stored in `result/test/` (`scores/` and `predictions/`) and discussed in `../training/README.md` under Final test.

## Thinking mode

Qwen3 can write its reasoning in a `<think>` block before the answer. Training, evaluation and serving use the direct mode, in which the prompt ends with an empty think block. A pilot with the local 8 bit model on 21 prompts showed that the tuned model does not reason when the block is left open: it writes the final answer inside the block and does not close it. In one of twelve runs with an explicit request to think step by step, on a free-text question, it wrote real reasoning and closed the block.

`thinking_comparison.ipynb` measures this against the untuned model. The protocol is fixed before the run.

| Item | Setting |
| --- | --- |
| Sample | 30 prompts per task from the validation split, seed 13, the six original tasks. The test split is not used. |
| Systems | untuned Qwen3-1.7B, tuned model (adapter verified by hash) |
| Direct mode | prompt of training and evaluation, greedy decoding, token limits of the baseline |
| Thinking mode | chat template with `enable_thinking=True`, sampling with temperature 0.6, top-p 0.95, top-k 20, at most 1,536 new tokens, seed 13, one sample per prompt |
| Answer | text after the closing `</think>` tag, or after the opening tag when the block is not closed |
| Reasoning | closed block of at least 20 words that does not start with a JSON object or list |
| Metrics | share with reasoning, share of closed blocks, share cut off, mean tokens, task scores of the baseline |

Results are stored in `result/thinking/` (`scores/` and `predictions/`).

### Results

180 answers per row (6 tasks, 30 prompts each).

| Model | Mode | Answers with reasoning | Closed think block | Cut off | Mean tokens |
| --- | --- | --- | --- | --- | --- |
| Untuned | direct | 0.000 | 0.000 | 0.156 | 81 |
| Untuned | thinking | 0.983 | 0.983 | 0.022 | 668 |
| Tuned | direct | 0.000 | 0.000 | 0.000 | 23 |
| Tuned | thinking | 0.006 | 0.006 | 0.000 | 27 |

Share of answers with reasoning in the thinking mode, per task:

| Task | Untuned | Tuned | Mean tokens, untuned | Mean tokens, tuned |
| --- | --- | --- | --- | --- |
| `career_qa` | 1.00 | 0.03 | 1,065 | 52 |
| `job_to_skills` | 1.00 | 0.00 | 442 | 18 |
| `resume_job_matching` | 1.00 | 0.00 | 461 | 9 |
| `resume_to_profile` | 0.93 | 0.00 | 867 | 50 |
| `resume_to_skill_area` | 0.97 | 0.00 | 499 | 17 |
| `skill_extraction` | 1.00 | 0.00 | 677 | 17 |

Task scores on the same prompts (30 per task, so one example changes a score by 0.033):

| Metric | Untuned, direct | Untuned, thinking | Tuned, direct | Tuned, thinking |
| --- | --- | --- | --- | --- |
| matching, accuracy over 3 labels | 0.567 | 0.567 | 0.500 | 0.467 |
| matching, fit versus no-fit accuracy | 0.767 | 0.833 | 0.833 | 0.700 |
| skill extraction, phrase F1 | 0.381 | 0.567 | 0.686 | 0.590 |
| job to skills, exact main skill | 0.000 | 0.000 | 0.800 | 0.833 |
| skill area, exact main skill | 0.033 | 0.067 | 0.867 | 0.867 |
| skill area, years within one | 0.433 | 0.533 | 0.700 | 0.667 |
| resume to profile, exact whole answer | 0.800 | 0.267 | 1.000 | 1.000 |
| `career_qa`, word overlap F1 | 0.179 | 0.103 | 0.499 | 0.474 |

Observations:

* The untuned model reasons in 98 percent of the answers when the thinking mode is open. The tuned model reasons in 1 of 180 answers (`career_qa`) and otherwise writes the answer directly, with or without the open block. Fine-tuning on direct answers removed the thinking behaviour on all six tasks.
* Thinking is expensive: 668 tokens per answer for the untuned model against 27 for the tuned model, about 25 times more.
* For the untuned model, thinking helps on some tasks (skill extraction F1 from 0.381 to 0.567, fit versus no-fit from 0.767 to 0.833) and harms others (exact answer of `resume_to_profile` from 0.800 to 0.267, with 7 percent unreadable answers). It does not supply the label set of the dataset, so the main skill scores stay near zero.
* The tuned model in the direct mode matches or exceeds the untuned model in the thinking mode on seven of eight metrics. The exception is the three-label matching accuracy (0.500 against 0.567), a difference of two examples.
* The tuned model gains nothing from the thinking mode. The differences between its two columns come from the sampling of the thinking mode.

Limits: 30 prompts per task and one sample per prompt, so differences below about 0.1 are not reliable. The direct mode uses greedy decoding and the thinking mode uses sampling, so the comparison of the two modes also contains the effect of sampling. Only the validation split was used, and only the six original tasks.

