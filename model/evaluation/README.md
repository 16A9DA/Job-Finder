# Evaluation

| File | What it does |
| --- | --- |
| `baseline_qwen3.ipynb` | Colab notebook. Runs the untouched Qwen3-1.7B on a fixed sample of validation, scores it per task, and compares it with simple no-AI baselines. Everything is inside the notebook, no other files are needed. |
| `check_template.py` | Mac script. Checks that every training text starts with the exact inference prompt. |
| `audit_*.py` | Mac scripts. Data checks, see `../data/REBUILD_REPORT.md`. |

## Running the notebook

1. On the Mac, make the data zip from the repo root:

   ```
   cd model/data && zip -j ../colab_data.zip processed/*.jsonl manifests/processed_hashes.json
   ```

   The zip is ignored by git. It is about 26 MB.
2. Open `baseline_qwen3.ipynb` in Google Colab (File, Upload notebook).
3. Runtime, Change runtime type, T4 GPU.
4. Run the cells from top to bottom. The upload cell asks for `colab_data.zip`.
5. The last cell downloads the model answers and the scores. Keep both files, the tuned model is compared against them.

The second cell compares the three data files against hashes saved on the Mac, so the notebook stops if the data is not the file we built.

## Rules for fair comparison

* Use the same split, `PER_TASK` and `SEED` for the base model and the tuned model.
* Do not use the test split until the very end. Use validation while working.
* Score each task on its own. Strong_fit in matching has very few evaluation examples, so use the 3 label score.
