# checks the raw files: row counts, empty cells, emails, links, phones
# saves the numbers to manifests/raw_profile.json
# run: python model/scripts/inspect_raw.py
import json

import pandas as pd

from common import EMAIL, MANIFESTS, PHONE, RAW, URL

# file -> (reader, text columns to scan for personal data)
FILES = {
    "datasetmaster__resumes/master_resumes.jsonl": (lambda p: pd.read_json(p, lines=True), None),
    "ahmedheakl__resume-atlas/train.csv": (pd.read_csv, ["Text"]),
    "nonameee12233__job-resume-matching/cv.csv": (
        lambda p: pd.read_csv(p, usecols=["candidate_id", "resume_text", "clean_skills_json"]),
        ["resume_text"],
    ),
    "nonameee12233__job-resume-matching/job.csv": (
        lambda p: pd.read_csv(p, usecols=["job_id", "job_title", "job_description", "clean_skills_json"]),
        ["job_description"],
    ),
    "nonameee12233__job-resume-matching/matches.csv": (pd.read_csv, None),
    "lang-uk__recruitment-dataset-job-descriptions-english/data/train-00000-of-00001.parquet": (
        pd.read_parquet,
        ["Long Description"],
    ),
    "Pradeep016__career-guidance-qa-dataset/Career QA Dataset.csv": (pd.read_csv, ["question", "answer"]),
    "VamshiSurya__Career-Guidance/CareerCompassDataset.csv": (pd.read_csv, ["instruction", "response"]),
}


def main():
    report = {}
    for name, (reader, text_cols) in FILES.items():
        df = reader(RAW / name)
        info = {"rows": len(df), "columns": list(df.columns), "empty_cells": int(df.isna().sum().sum())}
        if text_cols:
            blob = "\n".join(df[c].astype(str).str.cat(sep="\n") for c in text_cols)
            info["emails"] = len(EMAIL.findall(blob))
            info["urls"] = len(URL.findall(blob))
            info["phones"] = len(PHONE.findall(blob))
        else:
            # structured file: scan the whole record as text
            blob = df.astype(str).to_string(index=False)
            info["emails"] = len(EMAIL.findall(blob))
            info["phones"] = len(PHONE.findall(blob))
        report[name] = info
        print(name, info["rows"], "rows | emails", info["emails"], "| phones", info["phones"])

    (MANIFESTS / "raw_profile.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
