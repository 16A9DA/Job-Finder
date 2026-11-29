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

PDF parsing needs system packages `tesseract` and `poppler`.

## Usage

API:

```bash
uvicorn main:app --reload
```

`POST /uploadfile` accepts a PDF. Response holds `Profile` and `Job`. Non PDF input returns 400. Processing failure returns 500.

Web:

```bash
cd frontend
python manage.py runserver
```

Data pipeline, from repo root:

```bash
python model/scripts/download.py
python model/scripts/prepare.py
python model/scripts/split.py
python model/evaluation/check_template.py
```

## Notes

Raw, interim and processed data and model weights stay out of git. Scripts rebuild the data. The adapter weights of the fine-tuned model (67 MB) are kept outside the repository, only their configuration is tracked.
