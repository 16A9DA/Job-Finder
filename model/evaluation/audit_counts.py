import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import MANIFESTS, PROCESSED, SYSTEM

SPLITS = ["train", "validation", "test"]
OUT = MANIFESTS / "audit"
BAD_TOKENS = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>"]
FIT = {"no_fit", "weak_fit", "medium_fit", "strong_fit"}


def load(split):
    return [json.loads(line) for line in open(PROCESSED / f"{split}.jsonl")]


def check_answer(task, answer):
    # returns an error text or None
    if task == "career_qa":
        return None if len(answer) > 20 else "answer too short"
    try:
        data = json.loads(answer)
    except ValueError:
        return "answer is not valid json"
    if task == "resume_to_profile":
        ok = isinstance(data, dict) and all(isinstance(data.get(k), list) for k in ("job_titles", "skills", "education"))
    elif task == "resume_to_skill_area":
        ok = isinstance(data, dict) and isinstance(data.get("main_skill"), str) and isinstance(data.get("experience_years"), (int, float))
    elif task == "job_to_skills":
        ok = isinstance(data, list) or (isinstance(data, dict) and {"job_title", "main_skill"} <= set(data))
    elif task == "resume_job_matching":
        ok = isinstance(data, dict) and set(data) == {"fit"} and data["fit"] in FIT
    elif task == "skill_extraction":
        ok = isinstance(data, dict) and isinstance(data.get("skills"), list) and isinstance(data.get("knowledge"), list)
    else:
        ok = False
    return None if ok else "json has the wrong shape"


def check_format(row):
    errors = []
    if set(row) != {"task", "source", "messages"}:
        errors.append("wrong keys")
    msgs = row.get("messages", [])
    if [m.get("role") for m in msgs] != ["system", "user", "assistant"]:
        return errors + ["wrong roles or order"]
    if any(not isinstance(m.get("content"), str) or not m["content"].strip() for m in msgs):
        errors.append("empty or non-string content")
    if msgs[0]["content"] != SYSTEM:
        errors.append("system prompt differs")
    for m in msgs:
        if any(t in m["content"] for t in BAD_TOKENS):
            errors.append("special token inside content")
    if msgs[2]["content"] != msgs[2]["content"].strip():
        errors.append("answer has outer whitespace")
    problem = check_answer(row["task"], msgs[2]["content"])
    if problem:
        errors.append(problem)
    return errors


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {s: load(s) for s in SPLITS}

    by_task = {s: dict(Counter(r["task"] for r in data[s])) for s in SPLITS}
    by_source = {s: dict(Counter(r["source"] for r in data[s])) for s in SPLITS}
    task_source = defaultdict(Counter)
    for s in SPLITS:
        for r in data[s]:
            task_source[r["task"]][r["source"]] += 1
    total = sum(len(v) for v in data.values())

    format_errors = {s: Counter() for s in SPLITS}
    for s in SPLITS:
        for r in data[s]:
            for e in check_format(r):
                format_errors[s][e] += 1

    result = {
        "totals": {s: len(data[s]) for s in SPLITS} | {"all": total},
        "by_task": by_task,
        "by_source": by_source,
        "task_source_total": {t: dict(c) for t, c in task_source.items()},
        "split_share_percent": {s: round(100 * len(data[s]) / total, 2) for s in SPLITS},
        "format_errors": {s: dict(c) for s, c in format_errors.items()},
    }
    (OUT / "counts.json").write_text(json.dumps(result, indent=2) + "\n")

    print("totals", result["totals"])
    for t in sorted({t for s in SPLITS for t in by_task[s]}):
        print(f"{t:22}", [by_task[s].get(t, 0) for s in SPLITS])
    print("sources")
    for src in sorted({x for s in SPLITS for x in by_source[s]}):
        print(f"  {src:50}", [by_source[s].get(src, 0) for s in SPLITS])
    print("format errors", result["format_errors"])


if __name__ == "__main__":
    main()
