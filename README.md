# Job Finder

## Overview

Career assistant for job seekers. It reads a CV, extracts the profile and suggests matching jobs. The language model behind it is Qwen3-1.7B, fine-tuned on employment tasks and compared with the untuned model. Results of the comparison are in `model/README.md`.

## Structure

| Path | Content |
| --- | --- |
| `main.py` | FastAPI app. PDF upload endpoint returning profile and job prediction. |
| `frontend/` | Django web app. Home and profile pages. |
| `model/` | Model work: overview and results of the comparison between the untuned and the tuned model. See `model/README.md`. |
| `model/data/` | Dataset collection, cleaning, split, manifests, synthetic resume data and reports. See `model/data/README.md`. |
| `model/scripts/` | Data pipeline scripts: download, prepare, split. |
| `model/evaluation/` | Baseline and final test notebooks, dataset audits and their results. See `model/evaluation/README.md`. |
| `model/training/` | Synthetic data generation, LoRA fine-tuning, adapter and results of each run. See `model/training/README.md`. |

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirement.txt
```

`requirement.txt` covers the web app and the API. The data pipeline and the tests use `model/requirements.txt`. PDF parsing needs the system packages `tesseract` and `poppler`.

## Usage

Web app:

```bash
cd frontend
python manage.py runserver
```

Settings come from the environment (`DJANGO_SECRET_KEY`, `DJANGO_DEBUG`, `DJANGO_ALLOWED_HOSTS`). The defaults are meant for local development.

Data pipeline, from the repo root:

```bash
pip install -r model/requirements.txt
python model/scripts/download.py
python model/scripts/prepare.py
python model/scripts/split.py
python model/evaluation/check_template.py
```

Tests:

```bash
python -m pytest model/tests
```

The tests cover the cleaning and splitting functions and check that notebooks, fingerprints, stored results and the numbers in the documentation agree.

## Status

| Part | State |
| --- | --- |
| Fine-tuned model and its evaluation | Complete. See `model/README.md`. |
| Web app (`frontend/`) | Pages for the home view and the profile. Not connected to the model. |
| API (`main.py`) | Prototype of the PDF upload endpoint. It imports `project` and `mlmodel`, which were removed from the repository together with the earlier parsing code, so it does not run in this state. The fine-tuned model replaces those modules. |

## Notes

Raw, interim and processed data and model weights stay out of git. Scripts rebuild the data. The adapter weights of the fine-tuned model (67 MB) are kept outside the repository in the Hugging Face repository `rayyantanweer/qwen3-career-adapter`, only their configuration is tracked.
