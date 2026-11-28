# Job Finder

## Overview

Career assistant. Reads a CV, extracts the profile, suggests matching jobs. Includes a fine-tuning pipeline for Qwen3-1.7B on career tasks.

## Structure

| Path | Content |
| --- | --- |
| `main.py` | FastAPI app. PDF upload endpoint returning profile and job prediction. |
| `frontend/` | Django web app. Home and profile pages. |
| `model/data/` | Dataset collection, cleaning, split, manifests, reports. See `model/data/README.md`. |
| `model/scripts/` | Data pipeline scripts: download, prepare, split. |
| `model/evaluation/` | Zero-shot baseline notebook and dataset audits. See `model/evaluation/README.md`. |
| `model/fineTuningQwen.ipynb` | Fine-tuning notebook. |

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

Raw, interim and processed data and model weights stay out of git. Scripts rebuild them.
