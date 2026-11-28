import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import MANIFESTS, PROCESSED, text_key

OUT = MANIFESTS / "audit"
SPLITS = ["train", "validation", "test"]


def job_text(task, user):
    # cut the job text out of the prompt
    if task == "resume_job_matching":
        return user.split("\n\nJob: ", 1)[1].split("\n", 1)[1]
    return user.split("Job description:\n", 1)[1]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seen = defaultdict(lambda: defaultdict(set))
    counts = Counter()
    for split in SPLITS:
        for line in open(PROCESSED / f"{split}.jsonl"):
            r = json.loads(line)
            if r["task"] not in ("job_to_skills", "resume_job_matching"):
                continue
            key = text_key(job_text(r["task"], r["messages"][1]["content"]), 400)
            seen[key][r["task"]].add(split)
            counts[f"{split}|{r['task']}"] += 1

    # one job text per key, which splits it appears in, over all tasks together
    all_splits = {k: set().union(*v.values()) for k, v in seen.items()}
    unique = Counter(s for v in all_splits.values() for s in v)
    result = {
        "examples": dict(counts),
        "unique_job_texts": len(seen),
        "unique_job_texts_by_split": dict(unique),
        "job_texts_in_more_than_one_split": sum(1 for v in all_splits.values() if len(v) > 1),
        "job_texts_used_by_both_tasks": sum(1 for v in seen.values() if len(v) == 2),
    }
    # a job used by both tasks must be in the same split for both
    both = [v for v in seen.values() if len(v) == 2]
    result["jobs_used_by_both_tasks_in_different_splits"] = sum(1 for v in both if len(set().union(*v.values())) > 1)
    # how many validation and test examples have their job text in train, in the other task
    train_jobs = {t: {k for k, v in seen.items() if "train" in v.get(t, ())} for t in ("job_to_skills", "resume_job_matching")}
    overlap = {}
    for split in ("validation", "test"):
        for task in ("job_to_skills", "resume_job_matching"):
            keys = [k for k, v in seen.items() if split in v.get(task, ())]
            overlap[f"{split}|{task}"] = {"unique_jobs": len(keys), **{f"in_train_of_{t}": sum(1 for k in keys if k in train_jobs[t]) for t in train_jobs}}
    result["eval_jobs_found_in_train"] = overlap

    (OUT / "jobs.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
