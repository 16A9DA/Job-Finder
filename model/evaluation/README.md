# Evaluation

Scoring for the six tasks, simple baselines, and the runner that gets answers from a model.

## Files

| File | What it does |
| --- | --- |
| `score.py` | Scores a file of predictions. Each line needs `task`, `gold` and `pred`. |
| `test_score.py` | Self test. Real validation answers must score 1.0, wrapped output the same, nonsense must count as invalid. |
| `baselines.py` | Scores simple rules with no AI. Results in `results/baselines.json`. |
| `run_model.py` | Asks a model for answers on a fixed sample of validation or test. Works with a LoRA adapter later. |
| `audit_*.py`, `check_template.py` | Data checks, see `../data/REBUILD_REPORT.md`. |

## Baseline run on Google Colab

Use a T4 runtime (Runtime, Change runtime type, T4 GPU). Each command is one Colab cell.

The repository is private, so Colab needs a read-only GitHub token. Create a fine-grained token with read access to this repository only, add it in Colab under Secrets (the key icon) with the name `GH_TOKEN`, and turn on notebook access. Never paste the token into a cell or commit it.

```python
from google.colab import userdata
token = userdata.get("GH_TOKEN")
!git clone -q https://{token}@github.com/16A9DA/Job-Finder.git
%cd Job-Finder
!pip -q install huggingface_hub pyarrow scikit-learn
```

If you prefer, make the repository public instead, or upload a zip of the repository to Colab or Drive and unzip it.

Rebuild the data. It downloads about 600 MB from Hugging Face.

```bash
!python model/scripts/download.py
!python model/scripts/prepare.py
!python model/scripts/split.py
!python model/scripts/fingerprint.py
```

The last command must print `identical` three times. If it says `DIFFERENT`, the library versions changed the split slightly. Then compare the line counts (41616, 6249, 6159) and tell me before using the results.

Check that the model loads on the T4. This downloads about 3.4 GB the first time and the run below reuses it.

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_name = "Qwen/Qwen3-1.7B"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)

print("Qwen loaded successfully!")
```

If this cell fails, fix it first, because `run_model.py` loads the model the same way. Free the GPU memory before the next command by running `del model` and `torch.cuda.empty_cache()` in a cell, or by restarting the runtime.

Run the untouched model on 200 examples per task from validation, then score it.

```bash
!python model/evaluation/run_model.py --split validation --per-task 200 --out model/evaluation/results/base_validation.jsonl
!python model/evaluation/score.py model/evaluation/results/base_validation.jsonl model/evaluation/results/base_validation_scores.json
```

A stopped run continues where it left off, because finished examples are skipped. Download `results/base_validation.jsonl` and the scores file, or copy them to Google Drive before the session ends.

Compare the scores with `results/baselines.json`. A model result only means something if it beats the simple baselines for the same task.

## Rules for fair comparison

* Use the same `--split`, `--per-task` and `--seed` for the base model and the tuned model.
* Do not tune anything on the test split. Use validation while working and test once at the end.
* Score each task on its own. Strong_fit in matching has only 6 and 10 evaluation examples, so use the 3 label score.
