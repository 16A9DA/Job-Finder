"""Download the approved datasets listed in manifests/datasets.json.

Files go to data/raw/<owner>__<name>/. A log with the exact Hub revision
and a file hash is written to manifests/download_log.json so the run
can be repeated and checked.

Run from the repo root:  python model/scripts/download.py
"""
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

DATA = Path(__file__).resolve().parents[1] / "data"
MANIFEST = DATA / "manifests" / "datasets.json"
LOG = DATA / "manifests" / "download_log.json"


def sha256(path):
    # hash the file in chunks so big files do not fill memory
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    approved = json.loads(MANIFEST.read_text())["approved"]
    api = HfApi()
    log = {}

    for entry in approved:
        repo = entry["id"]
        # pin the exact version, so later edits on the Hub do not change our data
        revision = api.dataset_info(repo).sha
        out = DATA / "raw" / repo.replace("/", "__")
        out.mkdir(parents=True, exist_ok=True)
        print(f"{repo} @ {revision[:8]}")

        files = {}
        for name in entry["files"]:
            path = hf_hub_download(
                repo_id=repo,
                filename=name,
                repo_type="dataset",
                revision=revision,
                local_dir=out,
            )
            files[name] = {"bytes": Path(path).stat().st_size, "sha256": sha256(path)}
            print(f"  {name}: {files[name]['bytes']} bytes")

        log[repo] = {"revision": revision, "license": entry["license"], "files": files}

    LOG.write_text(json.dumps(log, indent=2) + "\n")
    print(f"wrote {LOG}")


if __name__ == "__main__":
    main()
