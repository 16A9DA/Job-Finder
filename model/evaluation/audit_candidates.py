import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import EMAIL, MANIFESTS, PHONE, RAW, URL

REPO = "lang-uk/recruitment-dataset-candidate-profiles-english"
OUT = MANIFESTS / "audit"
MAIL_FRAGMENT = re.compile(r"\b[a-z0-9]{3,}(?:gmail|yahoo|hotmail|outlook)com\b")
TEN_DIGITS = re.compile(r"(?<!\d)\d{10}(?!\d)")
HANDLE = re.compile(r"(?i)(?:linkedin\.com/in/|github\.com/|t\.me/|telegram|skype)[\w./-]*")
# two capitalised words in a row, a rough guess for a person name
NAME = re.compile(r"\b[A-Z][a-z]{2,}\s+[A-Z][a-z]{2,}\b")
TEXT_COLS = ["Position", "Moreinfo", "Looking For", "Highlights", "CV"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    revision = HfApi().dataset_info(REPO).sha
    path = hf_hub_download(REPO, "data/train-00000-of-00001.parquet", repo_type="dataset", revision=revision, local_dir=RAW / REPO.replace("/", "__"))
    df = pd.read_parquet(path)
    print("rows", len(df), "columns", list(df.columns), "revision", revision[:8])

    result = {"revision": revision, "rows": len(df), "columns": list(df.columns)}
    result["language"] = df["CV_lang"].value_counts().head(5).to_dict()
    result["empty_cv"] = int((df["CV"].fillna("").str.strip().str.len() < 30).sum())

    # personal data per column, counted as rows that contain at least one hit
    per_col = {}
    for col in TEXT_COLS:
        s = df[col].fillna("").astype(str)
        per_col[col] = {
            "rows_with_email": int(s.str.contains(EMAIL).sum()),
            "rows_with_url": int(s.str.contains(URL).sum()),
            "rows_with_phone": int(s.str.contains(PHONE).sum()),
            "rows_with_ten_digits": int(s.str.contains(TEN_DIGITS).sum()),
            "rows_with_handle": int(s.str.contains(HANDLE).sum()),
            "rows_with_email_fragment": int(s.str.lower().str.contains(MAIL_FRAGMENT).sum()),
        }
    result["personal_data_by_column"] = per_col

    # names: how many CVs have something that looks like a person name at the very start
    cv = df["CV"].fillna("").astype(str)
    result["cv_starts_with_name_like_pair"] = int(cv.str[:60].str.contains(NAME).sum())
    result["cv_with_two_or_more_name_like_pairs_in_first_300_chars"] = int(cv.str[:300].apply(lambda t: len(NAME.findall(t)) >= 2).sum())

    result["median_chars"] = {c: int(df[c].fillna("").astype(str).str.len().median()) for c in TEXT_COLS}
    result["cv_chars_percentiles"] = {str(p): int(cv.str.len().quantile(p / 100)) for p in (50, 75, 90, 95, 99)}
    result["duplicate_cv_text"] = int(cv.duplicated().sum())
    result["unique_ids"] = int(df["id"].nunique())
    result["experience_years_non_empty"] = int(df["Experience Years"].notna().sum())
    result["primary_keyword_top"] = df["Primary Keyword"].value_counts().head(8).to_dict()
    result["position_empty"] = int((df["Position"].fillna("").str.strip() == "").sum())

    # examples of what survives, to read by hand
    sample = df[df["CV_lang"] == "en"].sample(6, random_state=1)
    result["samples"] = [{"Position": str(r.Position)[:120], "CV": str(r.CV)[:300]} for r in sample.itertuples()]

    (OUT / "candidates.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=1, default=str))
    for s in result["samples"][:4]:
        print("---", s["Position"], "|", s["CV"].replace("\n", " "))


if __name__ == "__main__":
    main()
