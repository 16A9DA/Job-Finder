# Training

LoRA fine-tuning of Qwen3-1.7B on the training split, evaluated against the baseline.

## Contents

| File | Purpose |
| --- | --- |
| `finetune_qwen3.ipynb` | Kaggle notebook. Rebuilds the dataset with the same pinned files and hash check as the baseline, trains a LoRA adapter, scores the fixed validation sample and runs a retention check. |

## Method

| Setting | Value |
| --- | --- |
| Base model | `Qwen/Qwen3-1.7B`, fp16 |
| Adapter | LoRA, rank 16, alpha 32, dropout 0.05, all attention and MLP projections |
| Optimiser | learning rate 2e-4, cosine schedule, 3% warmup |
| Batch | 4 per step, 8 accumulation steps, effective 32 |
| Sequence limit | 1536 tokens, longer examples are dropped |
| Loss | answer tokens and end marker only. The prompt is rendered as at inference with `enable_thinking=False`. |

`PILOT = True` trains on 2000 examples and scores 25 per task to test the pipeline. The full run uses all training examples and the same 200 per task sample as the baseline.

## Outputs

| File | Content |
| --- | --- |
| `ft_validation.jsonl` | Predictions on the validation sample |
| `ft_validation_scores.json` | Scores in the same format as `../evaluation/result/base_validation_scores.json`, plus training settings |
| `retention.jsonl` | Answers to general prompts with the adapter and with the base model |
| `adapter/` | LoRA weights, not tracked in git |

## Retention check

Twelve general prompts unrelated to the training tasks are answered with the adapter enabled and disabled, to check that conversational ability is kept.
