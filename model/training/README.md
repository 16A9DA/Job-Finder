# Training

LoRA fine-tuning of Qwen3-1.7B on the training split, evaluated against the baseline.

## Contents

| File | Purpose |
| --- | --- |
| `generate_resume_data.ipynb` | Kaggle notebook. A larger open model (Qwen3-8B) writes resume examples from the structured profiles of `datasetmaster/resumes`: resume generation, resume improvement and professional summary. Outputs are checked against the source and examples that add new facts are rejected. Test profiles are never used. |
| `finetune_qwen3.ipynb` | Kaggle notebook. Rebuilds the dataset with the same pinned files and hash check as the baseline, adds the synthetic resume examples (attached as a dataset and verified by hash), trains a LoRA adapter, scores the fixed validation sample, compares the base and the tuned model on the three resume tasks and runs a retention check. |

## Method

| Setting | Value |
| --- | --- |
| Base model | `Qwen/Qwen3-1.7B`, fp16 |
| Adapter | LoRA, rank 16, alpha 32, dropout 0.05, all attention and MLP projections |
| Optimiser | learning rate 2e-4, cosine schedule, 3% warmup |
| Batch | 1 per GPU, accumulation steps chosen so that the effective batch is 32 on any number of GPUs. Larger micro batches ran out of memory on GPU 0, which also collects the outputs of the second GPU. |
| Sequence limit | 1536 tokens, longer examples are dropped |
| Loss | answer tokens and end marker only. The prompt is rendered as at inference with `enable_thinking=False`. |

Training uses the 3,920 synthetic train examples and the original examples capped at 3,000 per task (15,181 of 41,616), 19,101 in total, to fit the compute budget. A pilot on two T4 GPUs processed 1.7 examples per second, so one pass over all 45,536 examples would take about 7.4 hours. Examples are at most 1,064 tokens long. No example exceeds the 1536 token limit.

`PILOT = True` trains on 2000 examples and scores 25 per task to test the pipeline. The full run uses all training examples and the same 200 per task sample as the baseline.

## Outputs

| File | Content |
| --- | --- |
| `ft_validation.jsonl` | Predictions on the validation sample |
| `ft_validation_scores.json` | Scores in the same format as `../evaluation/result/baseline/scores/base_validation_scores.json`, the resume task checks for the base and the tuned model, plus training settings |
| `synth_validation.jsonl` | Base and tuned answers for the resume tasks |
| `retention.jsonl` | Answers to general prompts with the adapter and with the base model |
| `adapter/` | LoRA weights, not tracked in git |

## Synthetic resume data

Qwen3-8B (Apache 2.0) is the teacher for `resume_generation` and `profile_summary`. `resume_improvement` is derived from the checked resumes, because asking the teacher to rewrite a one-line plain resume made it copy that style. Claude models are not used to create training data because the provider policy does not allow training another model on their outputs without authorization.

| Task | Input | Target |
| --- | --- | --- |
| `resume_generation` | structured profile | complete resume |
| `resume_improvement` | plain rendering of the profile, all fields the resume may use | the checked `resume_generation` output for the same profile |
| `profile_summary` | structured profile | summary of two to three sentences |

The source profiles look machine generated: 38,249 responsibility lines contain only 522 distinct sentences, five of them make 21.6 percent of all lines, and company names resemble generated names. The synthetic resumes therefore inherit generic duties that do not always fit the job title. They are used for format, structure and faithfulness, not as examples of realistic careers.

Capital-letter lines in the teacher output are repaired with the casing of the source words before the checks. An output is rejected when it is cut off, has the wrong length or sections, uses first person or filler phrases, misses companies of the profile, contains a number, capitalised name or tool name that the source does not, has bullet or summary lines whose longer words are mostly absent from the source, or writes a summary as bullets. The check does not detect new lower-case words, so a manual review of a sample is part of the procedure.

Outputs: `synthetic_raw.jsonl` (all teacher outputs), `synthetic_v2.jsonl` (kept examples in chat format), `synthetic_rejected.jsonl` and `synthetic_stats.json`. The results of the run are stored in `../data/synthetic/`. Rescoring of the raw outputs with updated checks runs on the saved raw file and needs no GPU.

Profiles with a one-off summary in a templated profile are skipped, since that text is random words.

## Retention check

Twelve general prompts unrelated to the training tasks are answered with the adapter enabled and disabled, to check that conversational ability is kept.

## Resume task evaluation

Free text has no exact reference, so every answer for resume generation, resume improvement and profile summary is checked for length, section layout, first person, filler phrases, capital-letter lines, and numbers, names or tools that the input does not contain. The share of answers that pass all checks is reported for the base and the tuned model on the same validation prompts, together with the word overlap with the reference text. The stored teacher outputs pass the same checks (100 percent for resumes and summaries), which is the upper reference.

## Result folders

Each run has its own folder under `result/`, with the same sub folders.

| Folder | Content |
| --- | --- |
| `result/<run>/scores/` | Score files |
| `result/<run>/predictions/` | Answers to the validation prompts |
| `result/<run>/retention/` | Answers to the general prompts with the adapter on and off |
| `result/<run>/adapter/` | LoRA adapter. Only `adapter_config.json` is tracked, the weights stay out of git. |

`pilot` and `pilot_2` are short test runs on 2,000 examples, the second one after the batch size fix. The full run is stored in `full`.
