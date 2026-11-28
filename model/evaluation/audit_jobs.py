import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import INTERIM, MANIFESTS, PROCESSED, RAW, clip, scrub, text_key

OUT = MANIFESTS / "audit"
SPLITS = ["train", "validation", "test"]
JOB_TASKS = ["job_to_skills", "resume_job_matching", "skills_gap"]
NONAME = RAW / "nonameee12233__job-resume-matching"


def s(v):
    return "" if pd.isna(v) else str(v).strip()


def skills(raw):
    try:
        return [x for x in json.loads(raw)]
    except (TypeError, ValueError):
        return []


def job_key(text):
    # first 400 letters and digits of the job text, same job reposted gets the same key
    return text_key(text, 400)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # split of each example, found by task and user text
    split_of = {}
    for split in SPLITS:
        for line in open(PROCESSED / f"{split}.jsonl"):
            r = json.loads(line)
            split_of[(r["task"], r["messages"][1]["content"])] = split

    # raw job table: key of the job text -> job ids, and skill list -> job ids
    jobs = pd.read_csv(NONAME / "job.csv", usecols=["job_id", "job_title", "job_description", "clean_skills_json"])
    key_to_ids, skills_to_ids = defaultdict(set), defaultdict(set)
    for r in jobs.itertuples():
        text = clip(scrub(s(r.job_description)), 1500)
        key_to_ids[job_key(text)].add(r.job_id)
        skills_to_ids[tuple(skills(r.clean_skills_json)[:20])].add(r.job_id)

    # every example gets a job key and a list of job ids when we can find them
    rows = []
    for task in JOB_TASKS:
        for line in open(INTERIM / f"{task}.jsonl"):
            x = json.loads(line)
            split = split_of.get((task, x["user"]))
            if split is None:
                continue
            ids = set()
            if task == "job_to_skills":
                key = job_key(x["user"].split("Job description:\n", 1)[1])
                if x["group"].startswith("job:"):
                    ids = {int(x["group"][4:])}
            elif task == "resume_job_matching":
                key = job_key(x["user"].split("\n\nJob: ", 1)[1].split("\n", 1)[1])
                ids = key_to_ids.get(key, set())
            else:
                have = x["user"].split("Required job skills: ", 1)[1].split("\n", 1)[0]
                ids = skills_to_ids.get(tuple(have.split(", ")), set())
                key = "skills:" + have
            rows.append({"task": task, "split": split, "key": key, "ids": ids, "source": x["source"], "x": x})

    result = {"examples_checked": Counter(r["task"] for r in rows)}

    # how many job ids can be pinned down for each task
    result["id_resolution"] = {}
    for task in JOB_TASKS:
        t = [r for r in rows if r["task"] == task]
        result["id_resolution"][task] = {
            "examples": len(t),
            "no_id_found": sum(1 for r in t if not r["ids"]),
            "one_id": sum(1 for r in t if len(r["ids"]) == 1),
            "many_ids": sum(1 for r in t if len(r["ids"]) > 1),
        }

    # job id view: splits where each job id appears, per task
    seen = defaultdict(lambda: defaultdict(set))
    for r in rows:
        for i in r["ids"]:
            seen[i][r["task"]].add(r["split"])
    result["job_ids_in_many_splits_within_task"] = {
        task: sum(1 for i in seen if len(seen[i].get(task, ())) > 1) for task in JOB_TASKS
    }
    result["job_ids_total_per_task"] = {task: sum(1 for i in seen if task in seen[i]) for task in JOB_TASKS}

    # for validation and test examples: does the same job appear in train, in each task?
    train_ids = {t: {i for i in seen if "train" in seen[i].get(t, ())} for t in JOB_TASKS}
    id_overlap = {}
    for task in JOB_TASKS:
        for split in ["validation", "test"]:
            ex = [r for r in rows if r["task"] == task and r["split"] == split and r["ids"]]
            id_overlap[f"{task}|{split}"] = {
                "examples_with_id": len(ex),
                **{f"job_in_train_of_{t}": sum(1 for r in ex if r["ids"] & train_ids[t]) for t in JOB_TASKS},
            }
    result["job_id_overlap_with_train"] = id_overlap

    # same question by text key, which also catches reposted jobs with different ids
    train_keys = {t: {r["key"] for r in rows if r["task"] == t and r["split"] == "train"} for t in JOB_TASKS}
    key_overlap = {}
    for task in JOB_TASKS:
        for split in ["validation", "test"]:
            ex = [r for r in rows if r["task"] == task and r["split"] == split and not r["key"].startswith("skills:")]
            if not ex:
                continue
            key_overlap[f"{task}|{split}"] = {
                "examples": len(ex),
                **{f"job_text_in_train_of_{t}": sum(1 for r in ex if r["key"] in train_keys[t]) for t in JOB_TASKS if t != "skills_gap"},
            }
    result["job_text_overlap_with_train"] = key_overlap

    # the skills gap prompt lists the job skills, which is the answer of job_to_skills for the same job
    required = defaultdict(list)
    for r in rows:
        if r["task"] == "skills_gap" and r["split"] == "train":
            have = r["x"]["user"].split("Required job skills: ", 1)[1].split("\n", 1)[0].split(", ")
            for i in r["ids"]:
                required[i].append(have)
    answer_leak = {}
    for split in ["validation", "test"]:
        ex = [r for r in rows if r["task"] == "job_to_skills" and r["split"] == split and r["ids"]]
        in_prefix = in_set = 0
        for r in ex:
            ans = json.loads(r["x"]["assistant"])
            lists = [l for i in r["ids"] for l in required.get(i, [])]
            in_prefix += any(l[: len(ans)] == ans for l in lists)
            in_set += any(set(ans) <= set(l) for l in lists)
        answer_leak[split] = {"job_to_skills_examples_with_id": len(ex), "answer_is_prefix_of_a_train_gap_prompt": in_prefix, "answer_inside_a_train_gap_prompt": in_set}
    result["job_to_skills_answer_visible_in_train_skills_gap_prompts"] = answer_leak

    # reposts inside one source
    by_source = defaultdict(list)
    for r in rows:
        if r["task"] == "job_to_skills":
            by_source[r["source"]].append(r["key"])
    result["job_to_skills_repeated_job_text"] = {
        src: {"examples": len(k), "unique_texts": len(set(k)), "texts_used_more_than_once": sum(1 for v in Counter(k).values() if v > 1)}
        for src, k in by_source.items()
    }

    # nonameee and djinni sharing the same job text
    a = {r["key"] for r in rows if r["task"] == "job_to_skills" and r["source"].startswith("nonameee")}
    b = {r["key"] for r in rows if r["task"] == "job_to_skills" and r["source"].startswith("lang-uk")}
    result["job_text_shared_between_sources"] = len(a & b)

    (OUT / "jobs.json").write_text(json.dumps(result, indent=2, default=list) + "\n")
    print(json.dumps(result, indent=2, default=list))


if __name__ == "__main__":
    main()
