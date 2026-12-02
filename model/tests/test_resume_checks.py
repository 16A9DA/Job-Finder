import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "model" / "serving"))
from resume_checks import check_text


def test_checks_reproduce_the_scores_of_the_final_test():
    scores = json.loads((ROOT / "model/evaluation/result/test/scores/test_scores.json").read_text())["resume_tasks"]
    rows = [json.loads(line) for line in open(ROOT / "model/evaluation/result/test/predictions/resume_test.jsonl")]
    for model in ("base", "tuned"):
        for task, stored in scores[model].items():
            subset = [r for r in rows if r["model"] == model and r["task"] == task]
            valid = sum(1 for r in subset if not check_text(task, r["pred"], r["user"], r["cut_off"]))
            assert round(valid / len(subset), 3) == stored["valid_share"], (model, task)


def test_training_targets_pass_the_checks():
    rows = [json.loads(line) for line in open(ROOT / "model/data/synthetic/synthetic_v2.jsonl")][:400]
    for r in rows:
        assert not check_text(r["task"], r["messages"][2]["content"], r["messages"][1]["content"], False)


def test_an_answer_with_invented_content_is_rejected():
    user = 'Write a professional summary of 2 to 3 sentences for this profile.\n\nProfile:\n{"skills": ["Python"], "summary": "Developer with Python experience."}'
    good = "Developer with Python experience who writes clear and tested code for data projects in several teams."
    bad = good + " Certified in Kubernetes with 12 years at Google."
    assert "invented" not in check_text("profile_summary", good, user, False)
    assert "invented" in check_text("profile_summary", bad, user, False)
