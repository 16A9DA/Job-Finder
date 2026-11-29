# Qwen3-1.7B career adapter, pilot_2

LoRA adapter of a short test run of `model/training/finetune_qwen3.ipynb` (rerun with one example per GPU per step). The settings are those of the full run (`../../full/adapter/README.md`), trained on 2,000 examples for 32 optimizer steps. It only tested the pipeline and is not used for results.

| File | Content |
| --- | --- |
| `adapter_model.safetensors` | Adapter weights, not tracked in git |
| `adapter_config.json` | LoRA configuration |
