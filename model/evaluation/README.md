# Evaluation

Zero-shot baseline for Qwen3-1.7B and data quality checks.

## Contents

| File | Purpose |
| --- | --- |
| `baseline_qwen3.ipynb` | Notebook for Kaggle or Colab. Rebuilds the dataset from the pinned Hugging Face files, evaluates the untouched model on a fixed validation sample, and compares it with rule-based baselines. |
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

Outputs:

| File | Content |
| --- | --- |
| `base_validation.jsonl` | One record per answer: task, prompt, reference, prediction, `cut_off` flag |
| `base_validation_with_labels.jsonl` | Same for the label-list variant (skill area and main skill) |
| `base_validation_scores.json` | Scores of the model, the variant and the baselines, cut-off share, token limits, sample settings |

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
