import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import MANIFESTS, PROCESSED, text_key

OUT = MANIFESTS / "audit"
SPLITS = ["train", "validation", "test"]
THRESHOLDS = [0.99, 0.95, 0.9, 0.8]


def resume_part(task, user):
    # cut the resume or cv out of the prompt
    text = user.split("Resume:\n", 1)[1] if "Resume:\n" in user else user.split("CV:\n", 1)[1]
    return text.split("\n\nJob: ", 1)[0] if task == "resume_job_matching" else text


def job_part(task, user):
    if task == "resume_job_matching":
        return user.split("\n\nJob: ", 1)[1]
    return user.split("Job description:\n", 1)[1]


# pool name -> (tasks, function that cuts the text out)
POOLS = {
    "resume": (["resume_to_profile", "resume_job_matching", "resume_to_skill_area"], resume_part),
    "job": (["job_to_skills", "resume_job_matching"], job_part),
    "question": (["career_qa"], lambda task, user: user),
    "sentence": (["skill_extraction"], lambda task, user: user.split("Sentence:\n", 1)[1]),
}


def near_duplicates(docs):
    # docs: list of (split, task, text). Returns, per eval split and task, the best match in train
    texts = [d[2] for d in docs]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, max_features=150000, sublinear_tf=True, dtype=np.float32)
    x = vec.fit_transform(texts)
    train_idx = np.array([i for i, d in enumerate(docs) if d[0] == "train"])
    train_x = x[train_idx].T.tocsc()
    result = defaultdict(lambda: Counter())
    best = {}
    for split in ["validation", "test"]:
        idx = [i for i, d in enumerate(docs) if d[0] == split]
        for start in range(0, len(idx), 400):
            chunk = idx[start : start + 400]
            sim = (x[chunk] @ train_x).toarray()
            top = sim.argmax(axis=1)
            for row, i in enumerate(chunk):
                score = float(sim[row, top[row]])
                task, answer = docs[i][1], docs[i][3]
                neighbor = docs[train_idx[top[row]]]
                src_task = neighbor[1]
                best[i] = (score, src_task)
                key = f"{split}|{task}"
                result[key]["n"] += 1
                for t in THRESHOLDS:
                    if score >= t:
                        result[key][f"sim>={t}"] += 1
                        if src_task != task:
                            result[key][f"sim>={t}_from_other_task"] += 1
                        elif neighbor[3] == answer:
                            # same task and the neighbor has the same answer
                            result[key][f"sim>={t}_same_answer"] += 1
    return result, best


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {s: [json.loads(l) for l in open(PROCESSED / f"{s}.jsonl")] for s in SPLITS}
    report = {}
    examples = {}

    for pool, (tasks, cut) in POOLS.items():
        docs, seen = [], set()
        for split in SPLITS:
            for r in rows[split]:
                if r["task"] not in tasks:
                    continue
                text = cut(r["task"], r["messages"][1]["content"])
                # one copy of each text per split and task, matching has the same resume many times
                key = (split, r["task"], text_key(text, 400))
                if key in seen:
                    continue
                seen.add(key)
                docs.append((split, r["task"], text, r["messages"][2]["content"]))

        # exact: same text key in more than one split, inside or across tasks
        where = defaultdict(set)
        for split, task, text, _ in docs:
            where[text_key(text, 400)].add(split)
        exact = {
            "unique_texts": len(where),
            "texts_in_more_than_one_split": sum(1 for v in where.values() if len(v) > 1),
        }
        near, best = near_duplicates(docs)
        report[pool] = {"documents": Counter(f"{d[0]}|{d[1]}" for d in docs), "exact": exact, "near_duplicate_vs_train": {k: dict(v) for k, v in near.items()}}

        # keep the closest pairs so they can be read by hand
        top = sorted(best.items(), key=lambda kv: -kv[1][0])[:3]
        examples[pool] = [{"similarity": round(sc, 3), "eval_split": docs[i][0], "eval_task": docs[i][1], "matched_train_task": t, "text_start": docs[i][2][:220]} for i, (sc, t) in top]
        print(pool, json.dumps(report[pool]["exact"]), flush=True)

    (OUT / "dupes.json").write_text(json.dumps({"report": report, "closest_examples": examples}, indent=2) + "\n")
    for pool, r in report.items():
        print("==", pool)
        for k, v in sorted(r["near_duplicate_vs_train"].items()):
            print(f"  {k:36}", {a: b for a, b in v.items()})


if __name__ == "__main__":
    main()
