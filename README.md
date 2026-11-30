# Job Finder

Machine learning based application for intelligent job matching and career profile optimisation. Thesis project.

## Overview

The application is built for job seekers. A CV is read, a profile is extracted, jobs are matched and the CV is improved. The language model behind it is Qwen3-1.7B, fine-tuned on employment tasks with a LoRA adapter and compared with the untuned model on a held-out test split. The results of the comparison are in `model/README.md`.

## Structure

| Path | Content |
| --- | --- |
| `model/` | Model work: data, baseline, synthetic data, fine-tuning, evaluation and local serving. Overview and results in `model/README.md`. |
| `model/data/` | Dataset collection, cleaning, split, manifests, synthetic resume data and reports. See `model/data/README.md`. |
| `model/scripts/` | Data pipeline scripts: download, prepare, split. |
| `model/evaluation/` | Baseline and final test notebooks, dataset audits and their results. See `model/evaluation/README.md`. |
| `model/training/` | Synthetic data generation, LoRA fine-tuning, adapter and results of each run. See `model/training/README.md`. |
| `model/serving/` | Merge of the adapter into the base model and its use through Ollama. See `model/serving/README.md`. |
| `model/tests/` | Automated tests of the data functions and of the consistency of the repository. |
| `orchestrator/` | LangGraph workflow around the model: state, checkpointer, guardrails and human approval steps. See `orchestrator/README.md`. |
| `frontend/` | Django web application. Home and profile pages. |
| `main.py` | Earlier prototype of a FastAPI endpoint for PDF upload. |

## Environment

| File | Used for |
| --- | --- |
| `requirement.txt` | Web application and API |
| `model/requirements.txt` | Data pipeline, audits and model tests |
| `orchestrator/requirements.txt` | Orchestrator and its tests |

PDF parsing needs the system packages `tesseract` and `poppler`. The notebooks of the model work were run on Kaggle with two T4 GPUs and install their own packages.

## Commands

Web application:

```bash
cd frontend
python manage.py runserver
```

The settings are read from the environment variables `DJANGO_SECRET_KEY`, `DJANGO_DEBUG` and `DJANGO_ALLOWED_HOSTS`. The defaults are meant for local development.

Data pipeline, from the repository root:

```bash
python model/scripts/download.py
python model/scripts/prepare.py
python model/scripts/split.py
python model/evaluation/check_template.py
```

Tests:

```bash
python -m pytest model/tests
python -m pytest orchestrator/tests
```

The tests cover the cleaning and splitting functions and check that notebooks, fingerprints, stored results and the numbers in the documentation agree.

## Status

| Part | State |
| --- | --- |
| Fine-tuned model and its evaluation | Complete. See `model/README.md`. |
| Local serving of the model | Complete. The 8 bit model runs through Ollama at about 40 tokens per second on an Apple M3. |
| Orchestrator | Implemented and tested with a fake model, and run end to end with the real model. Sending is limited to an outbox, the Greenhouse source is not yet tested against the live service. |
| Web application | Pages for the home view and the profile. Not connected to the model. |
| API prototype (`main.py`) | Imports the modules `project` and `mlmodel`, which were removed from the repository together with the earlier parsing code, so it does not run in this state. The model and the orchestrator take its place. |

## Notes

Raw, interim and processed data and model weights are not tracked in git. Scripts rebuild the data. The adapter weights of the fine-tuned model (67 MB) are stored in the Hugging Face repository `rayyantanweer/qwen3-career-adapter`, and only their configuration is tracked.
