# Job Finder

## Overview

Resume PDF in. Profile JSON and matching jobs out.

1. FastAPI receives uploaded PDF as bytes.
2. `pypdf` extracts text. Scanned PDF falls back to OCR (`pdf2image` + Tesseract).
3. Local `llama3` model (Ollama) extracts name, email, phone, location, jobs, education, skills.
4. TF-IDF + MLP classifier maps each skill to a job position.
5. Cosine similarity finds closest dataset row for company, description, salary.

```mermaid
flowchart TD
    A["Upload PDF"] --> B["UploadFile bytes"]
    B --> C["io.BytesIO"]
    C --> D["PdfReader or OCR"]
    D --> E["llama3 via pdf_to_json()"]
    E --> F["Profile JSON"]
    F --> G["Skills to ML model"]
    G --> H["Jobs"]
```

## Files

| File | Role |
| --- | --- |
| `main.py` | FastAPI app. Endpoints `/` and `/uploadfile`. |
| `project.py` | PDF text extraction, OCR, llama3 profile extraction. |
| `mlmodel.py` | Dataset load and clean, model training, job prediction. |
| `MLtraining.ipynb` | Training experiments. |
| `requirement.txt` | Python dependencies. |
| `frontend/` | Django sample frontend. Home and profile pages. |

## Install

System tools:

```bash
brew install tesseract poppler ollama
ollama pull llama3
```

Python:

```bash
pip install -r requirement.txt
pip install uvicorn
```

## Usage

Start server. Ollama must be running.

```bash
uvicorn main:app --reload
```

Upload resume:

```bash
curl -X POST -F "file=@resume.pdf;type=application/pdf" http://127.0.0.1:8000/uploadfile
```

Response:

```json
{
  "Profile": {"Name": "", "Email": "", "Phone_Number": "", "Location": "", "Job": [], "Education": "", "skills": []},
  "Job": {"Positions": [], "Companies": [], "Descriptions": [], "Salaries": []}
}
```

Errors: `400` for non-PDF upload. `500` for processing failure.

Frontend sample. Not connected to the API. Uses sample data only.

```bash
python frontend/manage.py runserver 8001
```

Open `http://127.0.0.1:8001/`. Pages: `/` AI Assistant, `/profile/` Career Profile with sample resume upload.

Train and inspect model alone:

```bash
python mlmodel.py
```

## Notes

Model trains at server startup from the Hugging Face dataset `hanshan1988/recruitment-dataset-job-descriptions-english-sample-pt5`. First start downloads data.

## License

For educational purposes.
