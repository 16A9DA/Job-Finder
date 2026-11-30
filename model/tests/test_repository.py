import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = sorted((ROOT / "model").glob("*/*.ipynb"))
SYNTHETIC = ROOT / "model" / "data" / "synthetic"


def source(cell):
    return "".join(cell["source"])


def test_notebooks_are_valid_and_their_code_parses():
    import ast

    assert NOTEBOOKS
    for path in NOTEBOOKS:
        nb = json.loads(path.read_text())
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                lines = [l for l in cell["source"] if not l.lstrip().startswith(("!", "%"))]
                ast.parse("".join(lines))


def test_notebook_fingerprints_match_the_manifest():
    manifest = json.loads((ROOT / "model/data/manifests/processed_hashes.json").read_text())
    for path in NOTEBOOKS:
        text = path.read_text()
        for split in ("train", "validation", "test"):
            digest = manifest[split]["sha256"] if split in manifest else None
            if digest:
                assert digest in text, f"{path.name} lacks the fingerprint of {split}"


def test_synthetic_data_matches_its_fingerprint():
    import hashlib

    digest = hashlib.sha256((SYNTHETIC / "synthetic_v2.jsonl").read_bytes()).hexdigest()
    notebooks = (ROOT / "model/training/finetune_qwen3.ipynb").read_text()
    assert digest in notebooks


def test_synthetic_examples_use_only_train_and_validation_profiles():
    rows = [json.loads(line) for line in open(SYNTHETIC / "synthetic_v2.jsonl")]
    assert {r["split"] for r in rows} == {"train", "validation"}
    for r in rows:
        roles = [m["role"] for m in r["messages"]]
        assert roles == ["system", "user", "assistant"]


def test_stats_agree_with_the_data_file():
    stats = json.loads((SYNTHETIC / "synthetic_stats.json").read_text())
    rows = [json.loads(line) for line in open(SYNTHETIC / "synthetic_v2.jsonl")]
    counts = {}
    for r in rows:
        counts[r["task"]] = counts.get(r["task"], 0) + 1
    assert counts == stats["kept"]


def test_adapter_fingerprint_is_the_same_in_every_document():
    scores = json.loads((ROOT / "model/evaluation/result/test/scores/test_scores.json").read_text())
    final = (ROOT / "model/evaluation/final_test.ipynb").read_text()
    assert scores["adapter_sha256"] in final


def test_reported_test_scores_appear_in_the_overview():
    scores = json.loads((ROOT / "model/evaluation/result/test/scores/test_scores.json").read_text())
    readme = (ROOT / "model/README.md").read_text()
    tuned = scores["tuned"]
    values = [
        tuned["resume_job_matching"]["accuracy_3_labels_strong_merged_into_medium"],
        tuned["resume_job_matching"]["fit_vs_no_fit_accuracy"],
        tuned["skill_extraction"]["phrases_skills_and_knowledge"]["f1"],
        tuned["job_to_skills"]["title_and_main_skill"]["main_skill_exact"],
        tuned["resume_to_skill_area"]["main_skill_exact"],
        tuned["resume_to_profile"]["whole_example_exact"],
    ]
    for v in values:
        assert f"{v:.3f}" in readme, f"{v:.3f} missing in model/README.md"


def test_no_secrets_in_tracked_text():
    import subprocess

    pattern = re.compile(r"KGAT_[0-9a-f]{20,}|hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{30,}")
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
    for name in tracked:
        path = ROOT / name
        if path.suffix in {".md", ".py", ".ipynb", ".json", ".sh", ".txt"} and path.is_file():
            assert not pattern.search(path.read_text(errors="ignore")), name
