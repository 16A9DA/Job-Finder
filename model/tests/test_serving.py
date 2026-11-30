import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "model" / "serving"))
from prompt import SYSTEM, render


def test_prompt_builder_reproduces_the_prompts_of_the_evaluation():
    path = ROOT / "model/evaluation/result/test/predictions/tuned_test.jsonl"
    rows = [json.loads(line) for line in open(path)]
    assert len(rows) > 1000
    for r in rows:
        user = r["prompt"].split("<|im_start|>user\n", 1)[1].rsplit("<|im_end|>\n<|im_start|>assistant", 1)[0]
        assert render(user) == r["prompt"]


def test_system_message_is_the_one_of_training():
    assert SYSTEM == "You are a careful career assistant. Use only the information given."
