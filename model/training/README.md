# Training

## 1. Introduction

This folder holds the notebooks that create the synthetic resume data and train the LoRA adapter of Qwen3-1.7B, and the results of each training run.

### Folder structure

| Path | Purpose |
| --- | --- |
| `generate_resume_data.ipynb` | Kaggle notebook. A larger open model (Qwen3-8B) writes resume examples from the structured profiles of `datasetmaster/resumes`: resume generation, resume improvement and professional summary. Outputs are checked against the source and examples that add new facts are rejected. Test profiles are never used. |
| `finetune_qwen3.ipynb` | Kaggle notebook. Rebuilds the dataset with the same pinned files and hash check as the baseline, adds the synthetic resume examples (attached as a dataset and verified by hash), trains the adapter, scores the fixed validation sample, compares the base and the tuned model on the three resume tasks and runs a retention check. |
| `result/<run>/scores/` | Score files |
| `result/<run>/predictions/` | Answers to the validation prompts |
| `result/<run>/retention/` | Answers to the general prompts with the adapter on and off |
| `result/<run>/adapter/` | LoRA adapter with its own README. `adapter_config.json` and `README.md` are tracked, the weights stay out of git and the tokenizer is the one of the base model. |

The runs are `pilot` and `pilot_2` (short test runs on 2,000 examples, the second one after the batch size fix) and `full`, the reported run.

### Method

| Setting | Value |
| --- | --- |
| Base model | `Qwen/Qwen3-1.7B`, fp16 |
| Adapter | LoRA, rank 16, alpha 32, dropout 0.05, all attention and MLP projections |
| Optimiser | learning rate 2e-4, cosine schedule, 3% warmup |
| Batch | 1 per GPU, accumulation steps chosen so that the effective batch is 32 on any number of GPUs. Larger micro batches ran out of memory on GPU 0, which also collects the outputs of the second GPU. |
| Sequence limit | 1536 tokens, longer examples are dropped |
| Loss | answer tokens and end marker only. The prompt is rendered as at inference with `enable_thinking=False`. |

* Training data: the 3,920 synthetic train examples and the original examples capped at 3,000 per task (15,181 of 41,616), 19,101 in total.
* The cap fits the compute budget. A pilot on two T4 GPUs processed 1.7 examples per second, so one pass over all 45,536 examples would take about 7.4 hours.
* The longest example has 1,064 tokens, so none exceeds the limit.
* The notebook is stored with the settings of the reported run (`PILOT = False`). With `PILOT = True` it trains on 2,000 examples and scores 25 per task to test the pipeline.
* The full run scores the same 200 validation examples per task as the baseline.

### Synthetic resume data

Qwen3-8B (Apache 2.0) is the teacher for `resume_generation` and `profile_summary`. `resume_improvement` is derived from the checked resumes, because asking the teacher to rewrite a one-line plain resume made it copy that style. Claude models are not used to create training data because the provider policy does not allow training another model on their outputs without authorization.

| Task | Input | Target |
| --- | --- | --- |
| `resume_generation` | structured profile | complete resume |
| `resume_improvement` | plain rendering of the profile, all fields the resume may use | the checked `resume_generation` output for the same profile |
| `profile_summary` | structured profile | summary of two to three sentences |

* An output is rejected when it is cut off, has the wrong length or sections, uses first person or filler phrases, misses companies of the profile, contains a number, capitalised name or tool name that the source does not, has bullet or summary lines whose longer words are mostly absent from the source, or writes a summary as bullets.
* Capital-letter lines in the teacher output are repaired with the casing of the source words before the checks. The repair turned `NoSQL` into `no sql` in 54 of the 4,342 kept targets.
* The checks do not detect new lower-case words, so a manual review of a sample is part of the procedure.
* The source profiles look machine generated: 38,249 responsibility lines contain only 522 distinct sentences, and five of them make 21.6 percent of all lines. The synthetic resumes inherit generic duties. They are used for format, structure and faithfulness, not as examples of realistic careers.
* Profiles with a one-off summary in a templated profile are skipped, since that text is random words.
* Outputs: `synthetic_raw.jsonl` (all teacher outputs), `synthetic_v2.jsonl` (kept examples in chat format), `synthetic_rejected.jsonl` and `synthetic_stats.json`, stored in `../data/synthetic/`. Rescoring of the raw outputs with updated checks needs no GPU.

### Evaluation of the resume tasks

Free text has no exact reference, so every answer for the three resume tasks is checked for length, section layout, first person, filler phrases, capital-letter lines, and numbers, names or tools that the input does not contain. The share of answers that pass all checks is reported for the base and the tuned model on the same prompts, together with the word overlap with the reference text. The stored teacher outputs pass the same checks (100 percent for resumes and summaries), which is the upper reference.

A retention check answers twelve general prompts with the adapter enabled and disabled, to check that conversational ability is kept.

## 2. Results

### Validation, full run

19,101 training examples, one epoch, 597 optimizer steps. Evaluation uses the validation sample of the baseline (200 examples per task, seed 13). Files are in `result/full/`.

| Task | Metric | Rule | Base | Base with labels | Tuned |
| --- | --- | --- | --- | --- | --- |
| `resume_job_matching` | accuracy, 3 labels | 0.580 | 0.455 | n/a | 0.555 |
| `resume_job_matching` | fit versus no-fit accuracy | 0.695 | 0.670 | n/a | 0.730 |
| `skill_extraction` | phrase F1 | 0.225 | 0.324 | n/a | 0.571 |
| `job_to_skills` | exact main skill | 0.381 | 0.000 | 0.619 | 0.746 |
| `resume_to_skill_area` | exact main skill | 0.440 | 0.020 | 0.635 | 0.825 |
| `resume_to_skill_area` | experience years within one | 0.380 | 0.500 | n/a | 0.635 |
| `resume_to_profile` | exact whole answer | 0.000 | 0.655 | n/a | 0.995 |

* The tuned model is ahead of the base model on every task. Three-label matching is the only score below the rule baseline.
* `career_qa`: answers are as long as the reference (length ratio 1.0, base 6.7), none is cut off at the token limit (base 92 percent), and the word overlap with the reference rises from 0.19 to 0.53.
* The share of invalid outputs is 0 for every task with a fixed answer format.

Resume tasks, 60 validation examples each:

| Task | Valid, base | Valid, tuned | Invented facts, base | Invented facts, tuned | Overlap with reference, base | Overlap with reference, tuned |
| --- | --- | --- | --- | --- | --- | --- |
| `resume_generation` | 0.00 | 1.00 | 1.00 | 0.00 | 0.585 | 0.973 |
| `resume_improvement` | 0.00 | 1.00 | 0.00 | 0.00 | 0.939 | 0.969 |
| `profile_summary` | 0.60 | 1.00 | 0.40 | 0.00 | 0.528 | 0.774 |

* Retention: the tuned model answers the twelve general prompts correctly. Answers become shorter and lose markdown formatting.
* Small talk is answered as if the model had feelings, and one generated email states that a meeting was rescheduled instead of asking for it.

### Final test

The test split was evaluated once with `../evaluation/final_test.ipynb` after all settings, checks and the validation analysis were fixed. Same procedure as the validation baseline: 200 examples per task (`career_qa` 160), seed 13, greedy decoding. The adapter is the one of `result/full/adapter/` (SHA-256 `7af3a6c4...`). Files are in `../evaluation/result/test/`.

| Task | Metric | Rule | Base | Base with labels | Tuned | Tuned on validation |
| --- | --- | --- | --- | --- | --- | --- |
| `resume_job_matching` | accuracy, 3 labels | 0.550 | 0.495 | n/a | 0.630 | 0.555 |
| `resume_job_matching` | fit versus no-fit accuracy | 0.775 | 0.735 | n/a | 0.850 | 0.730 |
| `skill_extraction` | phrase F1 | 0.255 | 0.318 | n/a | 0.589 | 0.571 |
| `skill_extraction` | whole example exact | 0.185 | 0.245 | n/a | 0.500 | 0.420 |
| `job_to_skills` | skill list F1 (13 examples) | 0.444 | 0.011 | n/a | 0.470 | 0.409 |
| `job_to_skills` | exact main skill | 0.433 | 0.000 | 0.652 | 0.754 | 0.746 |
| `job_to_skills` | exact job title | 0.016 | 0.160 | n/a | 0.219 | 0.212 |
| `resume_to_skill_area` | exact main skill | 0.460 | 0.025 | 0.590 | 0.805 | 0.825 |
| `resume_to_skill_area` | experience years within one | 0.300 | 0.510 | n/a | 0.615 | 0.635 |
| `resume_to_profile` | exact whole answer | 0.000 | 0.660 | n/a | 0.985 | 0.995 |
| `resume_to_profile` | skills, job titles, education F1 | 1.000, 0.000, 0.000 | 0.913, 0.985, 0.941 | n/a | 1.000, 0.993, 1.000 | 1.000, 1.000, 1.000 |
| `career_qa` | answer length ratio to the reference | n/a | 6.78 | n/a | 0.95 | 1.00 |
| `career_qa` | word overlap F1 with the reference | n/a | 0.181 | n/a | 0.518 | 0.529 |

* Answers cut off at the token limit: `career_qa` 91 percent for the base model and 0 percent for the tuned model, 0 percent for every other task.
* The tuned model produced no invalid output in any task with a fixed answer format.
* Test scores of the tuned model are within 0.08 of the validation scores for every task, and some are higher. There is no sign that the choices made on the validation split inflated the validation results.
* The tuned model is better than the untuned model on every task. For matching the paired difference over the 200 examples is 0.135 (95 percent bootstrap interval 0.065 to 0.205) for three labels and 0.115 (0.065 to 0.170) for fit versus no-fit.
* On the test sample the tuned model also beats the TF-IDF baseline for matching (0.630 against 0.550), which it did not on validation (0.555 against 0.580). With 200 examples the margin of a single score is about 0.06, so this ordering is not stable.
* The skill list score of `job_to_skills` rests on 13 examples and is not informative.

Resume tasks on 60 test profiles that were not used to create training data:

| Task | Valid, base | Valid, tuned | Invented facts, base | Invented facts, tuned |
| --- | --- | --- | --- | --- |
| `resume_generation` | 0.000 | 0.917 | 1.000 | 0.033 |
| `resume_improvement` | 0.000 | 0.950 | 0.033 | 0.000 |
| `profile_summary` | 0.650 | 0.950 | 0.300 | 0.017 |

* The resume checks pass in 92 to 95 percent of the tuned answers on unseen profiles (100 percent on validation). The failures are filler phrases and invented tokens in a few answers.

### Blind review

A pairwise review of 24 answers (8 per resume task) by a language model judge. Method, reasons and limits are in `result/full/review/README.md`.

| Task | Tuned preferred | Base preferred | Tie |
| --- | --- | --- | --- |
| `resume_generation` | 8 | 0 | 0 |
| `profile_summary` | 6 | 0 | 2 |
| `resume_improvement` | 3 | 3 | 2 |
| All | 17 | 3 | 4 |

* The review found that the tuned model drops a bullet in 6 of 60 improvement answers (base: 1 of 60).
* It also found that the casing repair of the teacher data turned `NoSQL` into `no sql` in 54 training targets.

## 3. Limits

* Matching with three labels stays below the TF-IDF baseline on validation (0.555 against 0.580). The improvement is clearer for fit versus no-fit.
* The resume checks are the rules that filtered the training data, so a valid answer shows that the trained format is followed and no facts are added, not that the resume is good. A manual review is needed for a quality claim.
* About 95 percent of the source profiles are templated, so the near perfect scores of `resume_to_profile` and the resume tasks describe this data, not unseen real resumes.
* Training used at most 3,000 examples per original task, and the validation sample is small for the resume tasks.
* The valid share of `resume_improvement` is a format effect. The base answers keep the facts and fail only the layout rule, and the blind review rates the two models equal on this task.
* The adapter weights are kept outside git.
