# Model

## 1. Introduction

This folder contains the language model of the project: the data, the fine-tuning of Qwen3-1.7B with a LoRA adapter, the evaluation against the untuned model and the local serving of the result. The model is meant for job seekers and handles nine employment tasks, from matching a resume to a job to writing a resume from a structured profile.

Research question: does fine-tuning a small pretrained language model on employment tasks improve its results on these tasks compared with the original model, while the model keeps its conversational ability?

### Tasks

| Task | Input | Answer |
| --- | --- | --- |
| `resume_job_matching` | resume and job | fit label (`no_fit`, `weak_fit`, `medium_fit`, `strong_fit`) |
| `skill_extraction` | sentence | skills and knowledge phrases |
| `job_to_skills` | job description | skill list, or job title and main skill |
| `resume_to_skill_area` | resume | main skill and years of experience |
| `resume_to_profile` | resume | job titles, skills and education as JSON |
| `career_qa` | question | free text answer |
| `resume_generation` | structured profile | resume text |
| `resume_improvement` | plain resume | restructured resume |
| `profile_summary` | structured profile | summary of two to three sentences |

### Folder structure

| Folder | Purpose |
| --- | --- |
| `data/` | The dataset: raw and processed files, the split into train, validation and test, the synthetic resume data, manifests with SHA-256 fingerprints and the reports. |
| `scripts/` | Python scripts that download, clean and split the data. |
| `evaluation/` | Baseline of the untuned model, final test, thinking mode comparison, dataset audits and all stored results. |
| `training/` | Notebooks that generate the synthetic resume data and train the adapter, with the results of each run. |
| `serving/` | Merge of the adapter into the base model, conversion for Ollama and the check of the converted model. |
| `tests/` | Automated tests of the scripts and of the consistency of the repository. |

Each folder has its own README with the details.

### Systems compared

| System | Description |
| --- | --- |
| Rule baseline | Majority label, TF-IDF similarity, phrase lexicon, keyword guess, copy rule. No model. |
| Base | Untuned Qwen3-1.7B, greedy decoding, task prompt only |
| Base with labels | Base model with the allowed labels in the prompt, for the two tasks that use a fixed label set |
| Tuned | Base model with the LoRA adapter (rank 16, learning rate 2e-4, one epoch, effective batch 32) |

### Pipeline and reproduction

| Step | Where | Result |
| --- | --- | --- |
| 1. Data collection and audit | `scripts/download.py`, `prepare.py`, `split.py` | 54,024 examples in six tasks, grouped split without leakage (train 41,616, validation 6,249, test 6,159), fixed by SHA-256 fingerprints |
| 2. Baseline of the untuned model | `evaluation/baseline_qwen3.ipynb` | Reference scores on the validation split, with rule-based baselines |
| 3. Synthetic resume data | `training/generate_resume_data.ipynb` | 4,342 checked examples for three resume tasks, written by Qwen3-8B (stored in `data/synthetic/`) |
| 4. Fine-tuning | `training/finetune_qwen3.ipynb` | LoRA adapter, 597 optimizer steps on 19,101 examples |
| 5. Final test | `evaluation/final_test.ipynb` | One evaluation on the test split |
| 6. Thinking mode comparison | `evaluation/thinking_comparison.ipynb` | Untuned and tuned model with the thinking mode on and off |
| 7. Local serving | `serving/merge_adapter.py`, `serving/build_gguf.sh`, `serving/check_ollama.py` | 8 bit model for Ollama at about 40 tokens per second on an Apple M3 |

The notebooks were run on Kaggle with two T4 GPUs. The tests are run with `python -m pytest model/tests`.

## 2. Model performance

### Test split

The test split was used once, after all settings were fixed. Sample: 200 examples per task (160 for `career_qa`), seed 13.

| Task | Metric | Rule | Base | Base with labels | Tuned |
| --- | --- | --- | --- | --- | --- |
| `resume_job_matching` | accuracy, 3 labels | 0.550 | 0.495 | n/a | 0.630 |
| `resume_job_matching` | fit versus no-fit accuracy | 0.775 | 0.735 | n/a | 0.850 |
| `skill_extraction` | phrase F1 | 0.255 | 0.318 | n/a | 0.589 |
| `job_to_skills` | exact main skill | 0.433 | 0.000 | 0.652 | 0.754 |
| `resume_to_skill_area` | exact main skill | 0.460 | 0.025 | 0.590 | 0.805 |
| `resume_to_skill_area` | experience years within one | 0.300 | 0.510 | n/a | 0.615 |
| `resume_to_profile` | exact whole answer | 0.000 | 0.660 | n/a | 0.985 |
| `career_qa` | answers cut off at the token limit | n/a | 0.91 | n/a | 0.00 |

* The tuned model is better than the untuned model on every task.
* Matching improves by 0.135 for three labels (95 percent bootstrap interval 0.065 to 0.205).
* The untuned model scores close to 0 on main skill because it does not know the label set. With the labels in the prompt it reaches 0.652 and 0.590, and the tuned model is still higher.
* The untuned model answers `career_qa` with text that is too long: 91 percent of its answers are cut off. The tuned model is never cut off.
* The tuned scores on the test split are within 0.08 of the validation scores for every task.

### Resume tasks

60 test profiles that were not used to create training data. An answer is valid when it passes all rule checks (length, layout, no first person, no filler, no capital-letter lines, no invented facts).

| Task | Valid, base | Valid, tuned | Invented facts, base | Invented facts, tuned |
| --- | --- | --- | --- | --- |
| `resume_generation` | 0.00 | 0.92 | 1.00 | 0.03 |
| `resume_improvement` | 0.00 | 0.95 | 0.03 | 0.00 |
| `profile_summary` | 0.65 | 0.95 | 0.30 | 0.02 |

* The tuned model follows the resume format in 92 to 95 percent of the answers.
* The untuned model invents facts in every generated resume. The tuned model does so in 3 percent.
* A blind pairwise review of 24 answers by a language model judge prefers the tuned model in 17 pairs, the base model in 3, and 4 are ties (`training/result/full/review/`).

### Conversational ability

Twelve general prompts (explanation, code, arithmetic, translation, summary, advice, small talk) were answered with and without the adapter (`training/result/full/retention/`).

* The tuned model answers all twelve correctly.
* Its answers are shorter and contain no markdown.

### Thinking mode

Qwen3 can write its reasoning in a `<think>` block before the answer. All results above use the direct mode, in which the prompt ends with an empty think block. The comparison uses 30 validation prompts per task of the six original tasks (`evaluation/result/thinking/`).

| Task | Metric | Untuned model, thinking mode | Tuned model, direct mode |
| --- | --- | --- | --- |
| `resume_job_matching` | accuracy, 3 labels | 0.567 | 0.500 |
| `resume_job_matching` | fit versus no-fit accuracy | 0.833 | 0.833 |
| `skill_extraction` | phrase F1 | 0.567 | 0.686 |
| `job_to_skills` | exact main skill | 0.000 | 0.800 |
| `resume_to_skill_area` | exact main skill | 0.067 | 0.867 |
| `resume_to_skill_area` | experience years within one | 0.533 | 0.700 |
| `resume_to_profile` | exact whole answer | 0.267 | 1.000 |
| `career_qa` | word overlap F1 with the reference | 0.103 | 0.499 |
| all tasks | mean tokens per answer | 668 | 23 |
| all tasks | answers with reasoning | 0.983 | 0.000 |

* The tuned model in the direct mode equals or exceeds the untuned model in the thinking mode on seven of eight metrics. The exception is three-label matching, a difference of two examples.
* It needs about 25 times fewer tokens per answer.
* The tuned model does not reason when the thinking mode is opened (1 of 180 answers), because every training example contains an empty think block.

### Local serving

* The 8 bit model runs through Ollama at about 40 tokens per second on an Apple M3.
* On the resume tasks 166 of 180 answers pass the rule checks, against 169 for the evaluated fp16 model.

## 3. Limits

* About 95 percent of the profiles of the source dataset for resumes are templated, so the resume tasks describe this data and not unseen real resumes. The profile extraction scores are near perfect for this reason.
* Resume improvement is mostly a change of layout. The base model already keeps the facts, and the blind review rates the two models equal on this task.
* The rule checks of the resume tasks are the rules that filtered the training data. A valid answer shows that the trained format is followed and no facts are added, not that the resume is good.
* Three-label matching is ahead of the TF-IDF baseline on the test split (0.630 against 0.550) but behind it on validation (0.555 against 0.580). With 200 examples a score has a margin of about 0.06.
* The tuned model answers directly and does not reason. Open-ended reasoning was not evaluated.
* The thinking mode comparison uses 30 prompts per task, so differences below about 0.1 are not reliable.
* The synthetic resume data was written by Qwen3-8B. Claude models were not used to create training data.
* Training used at most 3,000 examples per original task because of the compute budget (Kaggle, two T4 GPUs).
* The adapter weights (67 MB) are not tracked in git. They are stored in the Hugging Face repository `rayyantanweer/qwen3-career-adapter` (private) with a model card, and their SHA-256 fingerprint is `7af3a6c49972aab775765beaaa6e2c6641218e54b6f68af608b44de361205a42`.
