import json
import re
import sys
import urllib.request
from pathlib import Path

from huggingface_hub import HfApi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import MANIFESTS

OUT = MANIFESTS / "audit"
WORDS = re.compile(r"(?i)kaggle|scrap|crawl|collected|source|derived|original|cite|citation|personal|anonymi|synthetic|generated|real |consent|copyright|terms")


def card_text(repo):
    url = f"https://huggingface.co/datasets/{repo}/raw/main/README.md"
    return urllib.request.urlopen(url, timeout=40).read().decode("utf8", "ignore")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((MANIFESTS / "datasets.json").read_text())["approved"]
    pinned = json.loads((MANIFESTS / "download_log.json").read_text())
    api = HfApi()
    result = {}

    for entry in manifest:
        repo = entry["id"]
        info = api.dataset_info(repo)
        card = info.card_data.to_dict() if info.card_data else {}
        license_now = card.get("license")
        text = card_text(repo)

        # card lines that talk about where the data comes from or how it may be used
        lines = [re.sub(r"\s+", " ", l).strip() for l in text.splitlines() if WORDS.search(l)]
        lines = [l[:260] for l in lines if 20 < len(l)][:8]

        result[repo] = {
            "license_in_manifest": entry["license"],
            "license_on_hub_now": license_now,
            "license_matches": [entry["license"]] == (license_now if isinstance(license_now, list) else [license_now]) or entry["license"] == license_now,
            "gated": info.gated,
            "private": info.private,
            "pinned_revision": pinned[repo]["revision"],
            "current_revision": info.sha,
            "revision_unchanged": pinned[repo]["revision"] == info.sha,
            "last_modified": str(info.last_modified)[:10],
            "card_has_source_section": bool(re.search(r"(?i)source data|dataset sources|data collection|source", text)),
            "card_mentions_personal_data": bool(re.search(r"(?i)personal|pii|anonymi", text)),
            "card_lines_about_origin": lines,
        }
        r = result[repo]
        print(repo, "| manifest:", r["license_in_manifest"], "| hub:", license_now, "| same revision:", r["revision_unchanged"], "| gated:", r["gated"])

    (OUT / "licenses.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
