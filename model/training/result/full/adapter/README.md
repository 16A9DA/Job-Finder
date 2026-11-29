# Qwen3-1.7B career adapter

LoRA adapter for `Qwen/Qwen3-1.7B` (Apache 2.0), trained on employment tasks. Full run of `model/training/finetune_qwen3.ipynb`.

## Training

| Setting | Value |
| --- | --- |
| Method | LoRA, rank 16, alpha 32, dropout 0.05 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Precision | fp16 base model, fp32 adapter weights |
| Optimiser | learning rate 2e-4, cosine schedule, 3 percent warmup |
| Steps | 597, one epoch, effective batch 32 |
| Examples | 19,101: 15,181 from the six original tasks (at most 3,000 per task) and 3,920 synthetic resume examples |
| Loss | answer tokens and the end marker only |

Tasks: resume and job matching, skill extraction, job to skills, resume to skill area, resume to profile, career questions, resume generation, resume improvement and profile summary. Data and its limits are described in `model/data/README.md`.

## Results

Scores on the fixed validation sample and the comparison with the untouched model are in `model/training/README.md` and `model/training/result/full/`.

## Usage

The prompt follows the chat template of the base model with `enable_thinking=False` and the system message `You are a careful career assistant. Use only the information given.`

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", torch_dtype="float16", device_map="auto")
model = PeftModel.from_pretrained(model, "model/training/result/full/adapter")
```

## Files

| File | Content |
| --- | --- |
| `adapter_model.safetensors` | Adapter weights, not tracked in git |
| `adapter_config.json` | LoRA configuration |

The tokenizer is the one of the base model.

## Limits

About 95 percent of the source profiles are templated, so the resume tasks describe this data and not unseen real resumes. Answers are shorter and plainer than those of the base model.
