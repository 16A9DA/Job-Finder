import json

import pandas as pd

from common import INTERIM, MANIFESTS, RAW, clip, scrub, text_key

SYSTEM = "You are a careful career assistant. Use only the information given."
SEED = 13
NONAME = RAW / "nonameee12233__job-resume-matching"


def s(value):
    # empty string for missing values
    return "" if pd.isna(value) else str(value).strip()


def example(task, source, group, user, assistant):
    return {"task": task, "source": source, "group": group, "user": user, "assistant": assistant}


def clean_list(items):
    # drop empty and unknown values, remove repeats, keep order
    seen, out = set(), []
    for item in items:
        item = s(item)
        if item and item.lower() != "unknown" and item.lower() not in seen:
            seen.add(item.lower())
            out.append(item)
    return out


def skill_list(raw):
    # skills are stored as a json text like ["python", "sql"]
    try:
        return clean_list(json.loads(raw))
    except (TypeError, ValueError):
        return []


def collect_names(node, out):
    # walks the nested skills object and gathers skill names
    if isinstance(node, dict):
        if isinstance(node.get("name"), str):
            out.append(node["name"])
        for value in node.values():
            if isinstance(value, (dict, list)):
                collect_names(value, out)
    elif isinstance(node, list):
        for value in node:
            if isinstance(value, str):
                out.append(value)
            else:
                collect_names(value, out)


# ---- task builders ----


def build_profiles():
    # structured resume -> resume text (we write it from the fields) -> small profile json
    out = []
    for line in open(RAW / "datasetmaster__resumes/master_resumes.jsonl"):
        r = json.loads(line)
        jobs = [e for e in (r.get("experience") or []) if isinstance(e, dict)]
        titles = clean_list(e.get("title") for e in jobs)[:5]

        names = []
        collect_names(r.get("skills"), names)
        skills = clean_list(names)[:30]

        education = []
        for e in r.get("education") or []:
            degree = e.get("degree") if isinstance(e, dict) else None
            if isinstance(degree, dict):
                education.append(f"{s(degree.get('level'))} {s(degree.get('field'))}".strip())
            elif degree:
                education.append(s(degree))
        education = clean_list(education)[:3]

        if not titles and not skills:
            continue

        parts = []
        for e in jobs[:4]:
            duties = "; ".join(s(d) for d in (e.get("responsibilities") or [])[:4])
            parts.append(f"{s(e.get('title'))} at {s(e.get('company'))}. {duties}")
        text = "EXPERIENCE\n" + "\n".join(parts)
        text += "\n\nEDUCATION\n" + "\n".join(education)
        text += "\n\nSKILLS\n" + ", ".join(skills)
        text = clip(scrub(text), 2000)

        user = "Extract the job titles, skills and education from this resume. Answer with JSON.\n\nResume:\n" + text
        target = {"job_titles": titles, "skills": skills, "education": education}
        out.append(example("resume_to_profile", "datasetmaster/resumes", text_key(text), user, json.dumps(target, ensure_ascii=False)))
    return out


def build_categories():
    df = pd.read_csv(RAW / "ahmedheakl__resume-atlas/train.csv")
    out = []
    for text, category in zip(df.Text, df.Category):
        text, category = clip(scrub(s(text)), 2000), s(category)
        user = "Which job category fits this resume? Answer with the category name only.\n\nResume:\n" + text
        out.append(example("resume_to_category", "ahmedheakl/resume-atlas", text_key(text), user, category))
    return out


def build_job_skills(jobs):
    out = []
    for _, j in jobs.iterrows():
        skills = skill_list(j.clean_skills_json)[:15]
        desc = clip(scrub(s(j.job_description)), 2000)
        if len(desc) < 100 or not skills:
            continue
        user = f"List the key skills this job requires, as a JSON list.\n\nJob title: {s(j.job_title)}\nJob description:\n{desc}"
        out.append(example("job_to_skills", "nonameee12233/job-resume-matching", f"job:{j.job_id}", user, json.dumps(skills)))

    # second source: one main skill per job, sampled so it does not drown the rest
    path = RAW / "lang-uk__recruitment-dataset-job-descriptions-english/data/train-00000-of-00001.parquet"
    df = pd.read_parquet(path, columns=["id", "Position", "Long Description", "Primary Keyword", "Long Description_lang"])
    df = df[df["Long Description_lang"] == "en"].sample(15000, random_state=SEED)
    for _, d in df.iterrows():
        desc = clip(scrub(s(d["Long Description"])), 2000)
        title, skill = s(d["Position"]), s(d["Primary Keyword"])
        if len(desc) < 100 or not title or not skill:
            continue
        user = "Give the job title and the main skill this job needs. Answer with JSON.\n\nJob description:\n" + desc
        target = {"job_title": title, "main_skill": skill}
        out.append(example("job_to_skills", "lang-uk/recruitment-dataset", f"djinni:{d['id']}", user, json.dumps(target, ensure_ascii=False)))
    return out


def sample_pairs(matches):
    # label counts are very uneven, so keep all strong ones and sample the rest
    parts = []
    for label, n in [("strong_positive", None), ("medium_positive", 5000), ("weak_positive", 5000)]:
        rows = matches[matches.label_strength == label]
        parts.append(rows if n is None else rows.sample(min(n, len(rows)), random_state=SEED))
    return pd.concat(parts)


def build_matching(cv, jobs, pairs):
    out = []
    for m in pairs.itertuples():
        c, j = cv.get(m.candidate_id), jobs.get(m.job_id)
        if c is None or j is None:
            continue
        user = (
            "Rate how well this resume fits the job. Answer with JSON: fit (weak_positive, medium_positive "
            "or strong_positive) and score from 0 to 1.\n\n"
            f"Resume:\n{c['text']}\n\nJob: {j['title']}\n{j['text']}"
        )
        target = {"fit": m.label_strength, "score": round(float(m.final_score), 2)}
        out.append(example("resume_job_matching", "nonameee12233/job-resume-matching", c["key"], user, json.dumps(target)))
    return out


def build_gap(cv, jobs, matches):
    out = []
    for m in matches.sample(8000, random_state=SEED + 1).itertuples():
        c, j = cv.get(m.candidate_id), jobs.get(m.job_id)
        if c is None or j is None:
            continue
        have, need = c["skills"][:30], j["skills"][:20]
        if len(need) < 3 or not have:
            continue
        owned = {x.lower() for x in have}
        target = {
            "matched": [x for x in need if x.lower() in owned],
            "missing": [x for x in need if x.lower() not in owned],
        }
        user = (
            f"Candidate skills: {', '.join(have)}\nRequired job skills: {', '.join(need)}\n\n"
            "Which required skills does the candidate have and which are missing? Answer with JSON keys matched and missing."
        )
        out.append(example("skills_gap", "derived from nonameee12233/job-resume-matching", c["key"], user, json.dumps(target)))
    return out


def build_qa():
    out = []
    sources = [
        ("Pradeep016__career-guidance-qa-dataset/Career QA Dataset.csv", "question", "answer", "Pradeep016/career-guidance-qa-dataset"),
        ("VamshiSurya__Career-Guidance/CareerCompassDataset.csv", "instruction", "response", "VamshiSurya/Career-Guidance"),
    ]
    for path, q_col, a_col, source in sources:
        df = pd.read_csv(RAW / path)
        for q, a in zip(df[q_col], df[a_col]):
            q, a = scrub(s(q)), scrub(s(a))
            out.append(example("career_qa", source, "qa:" + text_key(q), q, a))
    return out


# ---- cleaning ----


def finish(task, items):
    # drop broken rows, repeats and questions that have two different answers
    stats = {"built": len(items), "invalid": 0, "duplicate": 0, "conflict": 0}
    seen, kept = set(), []
    for x in items:
        if len(x["user"]) < 30 or not x["assistant"].strip():
            stats["invalid"] += 1
            continue
        key = (x["user"], x["assistant"])
        if key in seen:
            stats["duplicate"] += 1
            continue
        seen.add(key)
        kept.append(x)

    # q and a pairs may have several good answers, other tasks should have one
    if task != "career_qa":
        answers = {}
        for x in kept:
            answers.setdefault(x["user"], set()).add(x["assistant"])
        before = len(kept)
        kept = [x for x in kept if len(answers[x["user"]]) == 1]
        stats["conflict"] = before - len(kept)

    stats["kept"] = len(kept)
    with open(INTERIM / f"{task}.jsonl", "w") as f:
        for x in kept:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(task, stats)
    return stats


def load_matching_tables():
    cv_df = pd.read_csv(NONAME / "cv.csv", usecols=["candidate_id", "resume_text", "clean_skills_json"])
    job_df = pd.read_csv(NONAME / "job.csv", usecols=["job_id", "job_title", "job_description", "clean_skills_json"])
    matches = pd.read_csv(NONAME / "matches.csv", usecols=["candidate_id", "job_id", "final_score", "label_strength"])

    cv = {}
    for r in cv_df.itertuples():
        text = clip(scrub(s(r.resume_text)), 1500)
        cv[r.candidate_id] = {"text": text, "key": text_key(text), "skills": skill_list(r.clean_skills_json)}
    jobs = {}
    for r in job_df.itertuples():
        jobs[r.job_id] = {
            "title": s(r.job_title),
            "text": clip(scrub(s(r.job_description)), 1500),
            "skills": skill_list(r.clean_skills_json),
        }
    return cv, jobs, job_df, matches


def main():
    cv, jobs, job_df, matches = load_matching_tables()
    stats = {
        "resume_to_profile": finish("resume_to_profile", build_profiles()),
        "resume_to_category": finish("resume_to_category", build_categories()),
        "job_to_skills": finish("job_to_skills", build_job_skills(job_df)),
        "resume_job_matching": finish("resume_job_matching", build_matching(cv, jobs, sample_pairs(matches))),
        "skills_gap": finish("skills_gap", build_gap(cv, jobs, matches)),
        "career_qa": finish("career_qa", build_qa()),
    }
    (MANIFESTS / "prepare_stats.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
