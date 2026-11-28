# Evaluation

| File | What it does |
| --- | --- |
| `baseline_qwen3.ipynb` | Colab notebook. Rebuilds the data from the public Hugging Face files, runs the untouched Qwen3-1.7B on a fixed sample of validation, scores it per task, and compares it with simple no-AI baselines. Everything is inside the notebook. |
| `check_template.py` | Mac script. Checks that every training text starts with the exact inference prompt. |
| `audit_*.py` | Mac scripts. Data checks, see `../data/REBUILD_REPORT.md`. |

## Running the notebook

1. Open `baseline_qwen3.ipynb` in Google Colab (File, Open notebook, GitHub).
2. Runtime, Change runtime type, T4 GPU.
3. Run the cells from top to bottom. Nothing needs to be uploaded.
4. The data cells download about 600 MB and take a few minutes. They end with a hash check against the Mac copy. If it says DIFFERENT, stop and tell me before using the results.
5. The last cell downloads the model answers and the scores. Keep both files, the tuned model is compared against them.

The data cells are copies of `model/scripts/common.py`, `prepare.py` and `split.py`. If those scripts change, the notebook must be rebuilt from them.

## Rules for fair comparison

* Use the same split, `PER_TASK` and `SEED` for the base model and the tuned model.
* Do not use the test split until the very end. Use validation while working.
* Score each task on its own. Strong_fit in matching has very few evaluation examples, so use the 3 label score.
