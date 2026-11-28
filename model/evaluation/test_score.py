import json
import sys
from pathlib import Path

from score import parse, score_all

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import PROCESSED


def records(split, pred):
    # pred: function from gold answer to a fake model output
    out = []
    for line in open(PROCESSED / f"{split}.jsonl"):
        r = json.loads(line)
        gold = r["messages"][2]["content"]
        out.append({"task": r["task"], "gold": gold, "pred": pred(gold)})
    return out


def flat(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flat(v, prefix + k + ".")
        elif isinstance(v, float):
            yield prefix + k, v


def main():
    # 1. parser handles think blocks, code fences and text around the json
    assert parse('<think>\nhmm {"a": 2}\n</think>\n\n{"fit": "no_fit"}') == {"fit": "no_fit"}
    assert parse('Sure:\n```json\n["a", "b"]\n```') == ["a", "b"]
    assert parse("no json here") is None

    # 2. the real validation answers given back as predictions must score 1.0 on every metric
    perfect = score_all(records("validation", lambda g: g))
    checked = 0
    for key, value in flat(perfect):
        if key.startswith("career_qa") or "length" in key:
            continue
        # invalid output must be 0, every quality metric must be 1
        assert value == (0.0 if "invalid" in key else 1.0), (key, value)
        checked += 1
    print("perfect predictions:", checked, "metrics all as expected")

    # 3. the same answers wrapped in a think block and fences must score the same
    wrapped = score_all(records("validation", lambda g: "<think>\n\n</think>\n\n```json\n" + g + "\n```" if g.startswith(("{", "[")) else g))
    assert wrapped == perfect

    # 4. nonsense must not score well and must be counted as invalid
    broken = score_all(records("validation", lambda g: "I cannot help with that."))
    assert broken["resume_job_matching"]["invalid_output"] == 1.0
    assert broken["skill_extraction"]["phrases_skills_and_knowledge"]["f1"] == 0.0
    assert broken["resume_to_skill_area"]["main_skill_exact"] == 0.0

    print("scorer ok:", len(perfect), "tasks checked on", sum(1 for _ in open(PROCESSED / "validation.jsonl")), "real validation examples")


if __name__ == "__main__":
    main()
