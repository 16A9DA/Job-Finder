import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from score import norm, score_all

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import PROCESSED

OUT = Path(__file__).resolve().parent / "results"


def load(split):
    rows = []
    for line in open(PROCESSED / f"{split}.jsonl"):
        r = json.loads(line)
        rows.append({"task": r["task"], "user": r["messages"][1]["content"], "gold": r["messages"][2]["content"]})
    return rows


def of(rows, task):
    return [r for r in rows if r["task"] == task]


def sentence(user):
    return user.split("Sentence:\n", 1)[1]


def contains(text, phrase):
    # whole phrase match on normalised words
    return " " + phrase + " " in " " + text + " "


def lexicon_pick(text, lexicon):
    # all known phrases found in the text, dropping phrases inside a longer found phrase
    text = norm(text)
    found = [p for p in lexicon if contains(text, p)]
    return [p for p in found if not any(p != q and contains(q, p) for q in found)]


# ---- baselines, each returns a fake model output for every row ----


def matching(train, rows):
    # tf-idf similarity of resume and job, cut into no_fit, weak_fit and medium_fit by two thresholds from train
    def parts(user):
        body = user.split("Resume:\n", 1)[1]
        resume, job = body.split("\n\nJob: ", 1)
        return resume, job

    tr = of(train, "resume_job_matching")
    vec = TfidfVectorizer(stop_words="english", min_df=2, sublinear_tf=True, dtype=np.float32)
    vec.fit([t for r in tr for t in parts(r["user"])])

    def sims(items):
        a = vec.transform([parts(r["user"])[0] for r in items])
        b = vec.transform([parts(r["user"])[1] for r in items])
        return np.asarray(a.multiply(b).sum(axis=1)).ravel()

    s = sims(tr)
    gold = np.array([{"strong_fit": "medium_fit"}.get(json.loads(r["gold"])["fit"], json.loads(r["gold"])["fit"]) for r in tr])
    best, cuts = -1, (0, 0)
    grid = np.quantile(s, np.linspace(0.05, 0.95, 37))
    for t1 in grid:
        for t2 in grid[grid > t1]:
            pred = np.where(s < t1, "no_fit", np.where(s < t2, "weak_fit", "medium_fit"))
            acc = (pred == gold).mean()
            if acc > best:
                best, cuts = acc, (t1, t2)
    out = {}
    for r, v in zip(rows, sims(rows)):
        out[id(r)] = json.dumps({"fit": "no_fit" if v < cuts[0] else "weak_fit" if v < cuts[1] else "medium_fit"})
    return out, {"train_accuracy_3_labels": round(float(best), 4), "cuts": [round(float(c), 4) for c in cuts]}


def majority_fit(train, rows):
    c = Counter(json.loads(r["gold"])["fit"] for r in of(train, "resume_job_matching"))
    label = c.most_common(1)[0][0]
    return {id(r): json.dumps({"fit": label}) for r in rows}, {"label": label}


def skill_extraction(train, rows):
    # phrases seen in train answers, labelled with their most common type
    kinds = defaultdict(Counter)
    for r in of(train, "skill_extraction"):
        g = json.loads(r["gold"])
        for kind in ("skills", "knowledge"):
            for p in g[kind]:
                kinds[norm(p)][kind] += 1
    lexicon = {p: c.most_common(1)[0][0] for p, c in kinds.items() if p}
    out = {}
    for r in rows:
        found = lexicon_pick(sentence(r["user"]), lexicon)
        out[id(r)] = json.dumps({"skills": [p for p in found if lexicon[p] == "skills"], "knowledge": [p for p in found if lexicon[p] == "knowledge"]})
    return out, {"lexicon_size": len(lexicon)}


def empty_extraction(train, rows):
    return {id(r): json.dumps({"skills": [], "knowledge": []}) for r in rows}, {}


def job_to_skills(train, rows):
    lists, mains, titles = set(), Counter(), Counter()
    for r in of(train, "job_to_skills"):
        g = json.loads(r["gold"])
        if isinstance(g, list):
            lists |= {norm(x) for x in g}
        else:
            mains[g["main_skill"]] += 1
            titles[g["job_title"]] += 1
    top_title = titles.most_common(1)[0][0]
    out = {}
    for r in rows:
        text = norm(r["user"].split("Job description:\n", 1)[1])
        if isinstance(json.loads(r["gold"]), list):
            out[id(r)] = json.dumps(lexicon_pick(text, lists))
        else:
            # the known main skill that is written most often in the text, else the most common one
            counts = {m: len(re.findall(r"\b%s\b" % re.escape(norm(m)), text)) for m in mains}
            best = max(counts, key=counts.get) if max(counts.values()) else mains.most_common(1)[0][0]
            out[id(r)] = json.dumps({"job_title": top_title, "main_skill": best})
    return out, {"known_list_skills": len(lists), "known_main_skills": len(mains)}


def skill_area(train, rows):
    mains, years = Counter(), Counter()
    for r in of(train, "resume_to_skill_area"):
        g = json.loads(r["gold"])
        mains[g["main_skill"]] += 1
        years[g["experience_years"]] += 1
    top_year = years.most_common(1)[0][0]
    out = {}
    for r in rows:
        text = norm(r["user"].split("CV:\n", 1)[1])
        counts = {m: len(re.findall(r"\b%s\b" % re.escape(norm(m)), text)) for m in mains}
        best = max(counts, key=counts.get) if max(counts.values()) else mains.most_common(1)[0][0]
        out[id(r)] = json.dumps({"main_skill": best, "experience_years": top_year})
    return out, {"most_common_years": top_year}


def profile_rules(train, rows):
    # the scrubber turned line breaks into spaces, so the text is one line:
    # "EXPERIENCE ... EDUCATION ... SKILLS a, b, c". Only the skills list can be cut out reliably.
    out = {}
    for r in rows:
        text = r["user"].split("Resume:\n", 1)[1]
        skills = text.split(" SKILLS ", 1)[1] if " SKILLS " in text else ""
        out[id(r)] = json.dumps({"job_titles": [], "skills": [x.strip() for x in skills.split(",") if x.strip()], "education": []})
    return out, {"note": "copies the skills list only, titles and education are left empty"}


def run(name, fn, train, rows, task_filter):
    subset = [r for r in rows if r["task"] in task_filter]
    preds, info = fn(train, subset)
    records = [{"task": r["task"], "gold": r["gold"], "pred": preds[id(r)]} for r in subset]
    return score_all(records), info


def main():
    OUT.mkdir(exist_ok=True)
    train = load("train")
    report = {}
    for split in ("validation", "test"):
        rows = load(split)
        res = {}
        for name, fn, tasks in [
            ("matching_majority_label", majority_fit, {"resume_job_matching"}),
            ("matching_tfidf_similarity", matching, {"resume_job_matching"}),
            ("skill_extraction_empty_answer", empty_extraction, {"skill_extraction"}),
            ("skill_extraction_lexicon_from_train", skill_extraction, {"skill_extraction"}),
            ("job_to_skills_lexicon_and_keyword", job_to_skills, {"job_to_skills"}),
            ("skill_area_keyword_and_majority_years", skill_area, {"resume_to_skill_area"}),
            ("profile_copy_rules", profile_rules, {"resume_to_profile"}),
        ]:
            scores, info = run(name, fn, train, rows, tasks)
            res[name] = {"scores": scores, "info": info}
        report[split] = res
    (OUT / "baselines.json").write_text(json.dumps(report, indent=2) + "\n")

    for split, res in report.items():
        print("=====", split)
        for name, v in res.items():
            print("--", name, v["info"])
            print(json.dumps(v["scores"], indent=None)[:700])


if __name__ == "__main__":
    main()
