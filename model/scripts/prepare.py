import json
import re

import numpy as np
import pandas as pd

from common import INTERIM, MANIFESTS, RAW, SOCIAL, clip, scrub, split_name, text_key

SEED = 13
NONAME = RAW / "nonameee12233__job-resume-matching"
FIT_NAME = {"strong_positive": "strong_fit", "medium_positive": "medium_fit", "weak_positive": "weak_fit"}
# every distinct resume and job text, saved once so the examples only carry a short key
POOLS = {"resume": {}, "job": {}}


def s(value):
    # empty string for missing values
    return "" if pd.isna(value) else str(value).strip()


def example(task, source, user, assistant, resume=None, job=None, group=None, split=None):
    # resume, job and group are only used later to keep related examples in one split
    keys = {}
    for kind, text in (("resume", resume), ("job", job)):
        if text:
            keys[kind] = text_key(text, 400)
            POOLS[kind][keys[kind]] = text
    return {
        "task": task, "source": source, "user": user, "assistant": assistant,
        "resume_key": keys.get("resume"), "job_key": keys.get("job"), "group": group, "fixed_split": split,
    }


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


def norm(text):
    # lowercase, letters and digits only, so "Node.js," and "node js" compare equal
    return " " + re.sub(r"[^a-z0-9+#]+", " ", str(text).lower()).strip() + " "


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


def detok(text):
    # tokens joined with spaces, then spaces before punctuation removed
    text = re.sub(r" ([,.;:!?)\]])", r"\1", text)
    return re.sub(r"([(\[]) ", r"\1", text)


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
        out.append(example("resume_to_profile", "datasetmaster/resumes", user, json.dumps(target, ensure_ascii=False), resume=text))
    return out


def build_candidate_cvs():
    # real CVs, two labels the candidate wrote on the platform
    path = RAW / "lang-uk__recruitment-dataset-candidate-profiles-english/data/train-00000-of-00001.parquet"
    df = pd.read_parquet(path, columns=["CV", "Primary Keyword", "Experience Years"])
    df = df.dropna()
    df = df[df["CV"].str.len() >= 200]
    # leave out CVs that point to a person (handles, profiles)
    df = df[~df["CV"].str.contains(SOCIAL)]
    df = df.sample(12000, random_state=SEED)
    out = []
    for cv, keyword, years in zip(df["CV"], df["Primary Keyword"], df["Experience Years"]):
        text = clip(scrub(cv), 2000)
        if len(text) < 150 or not s(keyword):
            continue
        years = int(years) if float(years).is_integer() else float(years)
        user = "From this CV, give the candidate's main skill area and years of experience. Answer with JSON keys main_skill and experience_years.\n\nCV:\n" + text
        target = {"main_skill": s(keyword), "experience_years": years}
        out.append(example("resume_to_skill_area", "lang-uk/recruitment-dataset-candidate-profiles", user, json.dumps(target, ensure_ascii=False), resume=text))
    return out


def build_job_skills(job_df):
    out = []
    kept_skills = total_skills = 0
    for _, j in job_df.iterrows():
        desc = clip(scrub(s(j.job_description)), 2000)
        skills = skill_list(j.clean_skills_json)[:15]
        # keep only skills that are written in the text we show, so the answer can be found in the input
        text_norm = norm(desc)
        found = [x for x in skills if norm(x) in text_norm]
        total_skills += len(skills)
        kept_skills += len(found)
        if len(desc) < 100 or len(found) < 3:
            continue
        user = f"List the key skills this job requires that are written in the text, as a JSON list.\n\nJob title: {s(j.job_title)}\nJob description:\n{desc}"
        out.append(example("job_to_skills", "nonameee12233/job-resume-matching", user, json.dumps(found), job=desc))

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
        out.append(example("job_to_skills", "lang-uk/recruitment-dataset", user, json.dumps(target, ensure_ascii=False), job=desc))
    return out, {"nonameee_skills_seen": total_skills, "nonameee_skills_found_in_text": kept_skills}


def build_matching(rng):
    cv_df = pd.read_csv(NONAME / "cv.csv", usecols=["candidate_id", "resume_text", "clean_skills_json", "inferred_category"])
    job_df = pd.read_csv(NONAME / "job.csv", usecols=["job_id", "job_title", "job_description", "clean_skills_json", "category"])
    matches = pd.read_csv(NONAME / "matches.csv", usecols=["candidate_id", "job_id", "label_strength"])

    cv = {r.candidate_id: clip(scrub(s(r.resume_text)), 1500) for r in cv_df.itertuples()}
    jobs = {r.job_id: (s(r.job_title), clip(scrub(s(r.job_description)), 1500)) for r in job_df.itertuples()}
    cand_skills = {r.candidate_id: {x.lower() for x in skill_list(r.clean_skills_json)} for r in cv_df.itertuples()}
    job_skills = {r.job_id: {x.lower() for x in skill_list(r.clean_skills_json)} for r in job_df.itertuples()}
    cand_cat = {r.candidate_id: s(r.inferred_category).upper() or "UNKNOWN" for r in cv_df.itertuples()}
    job_cat = {r.job_id: s(r.category).upper() or "UNKNOWN" for r in job_df.itertuples()}

    # decide the split of every candidate and job first, with the same hash the split script uses.
    # A pair can only be used when both sides are in the same split, so we pick pairs split by split.
    csplit = {c: split_name("r:" + text_key(t, 400)) for c, t in cv.items()}
    jsplit = {j: split_name("j:" + text_key(t[1], 400)) for j, t in jobs.items()}
    matches = matches[[csplit[c] == jsplit[j] for c, j in zip(matches.candidate_id, matches.job_id)]].copy()
    matches["split"] = [csplit[c] for c in matches.candidate_id]

    # positives: train is capped, validation and test use every pair that exists
    quota = {"strong_positive": None, "medium_positive": 4000, "weak_positive": 4000}
    parts = []
    for split in ["train", "validation", "test"]:
        for label, n in quota.items():
            rows = matches[(matches.split == split) & (matches.label_strength == label)]
            take = rows if split != "train" or n is None else rows.sample(min(n, len(rows)), random_state=SEED)
            parts.append(take.assign(split=split))
    pairs = [(r.candidate_id, r.job_id, FIT_NAME[r.label_strength], r.split) for r in pd.concat(parts).itertuples()]

    # negatives: a candidate and a job with no skill in common, not listed as a match.
    # Half come from different categories and half from the same category. If all were
    # cross category the model could learn "different category means no fit" and skip the text.
    # These are derived, not human labelled.
    known = set(zip(matches.candidate_id, matches.job_id))
    per_kind = {"train": 2000, "validation": 400, "test": 400}
    for split, want in per_kind.items():
        cand_ids = [c for c in cv if csplit[c] == split]
        job_ids = [j for j in jobs if jsplit[j] == split]
        found = {"different": set(), "same": set()}
        tries = 0
        while min(len(v) for v in found.values()) < want and tries < 3000000:
            tries += 1
            c, j = cand_ids[rng.integers(len(cand_ids))], job_ids[rng.integers(len(job_ids))]
            if (c, j) in known or "UNKNOWN" in (cand_cat[c], job_cat[j]) or (cand_skills[c] & job_skills[j]):
                continue
            kind = "same" if cand_cat[c] == job_cat[j] else "different"
            if len(found[kind]) < want:
                found[kind].add((c, j))
        pairs += [(c, j, "no_fit", split) for kind in found for c, j in sorted(found[kind])]

    out, cross, by_split = [], {}, {}
    for c, j, label, split in pairs:
        title, desc = jobs[j]
        user = (
            "Rate how well this resume fits the job. Answer with JSON: fit is one of no_fit, weak_fit, medium_fit or strong_fit.\n\n"
            f"Resume:\n{cv[c]}\n\nJob: {title}\n{desc}"
        )
        out.append(example("resume_job_matching", "nonameee12233/job-resume-matching", user, json.dumps({"fit": label}), resume=cv[c], job=desc))
        stat = cross.setdefault(label, [0, 0])
        stat[0] += 1
        stat[1] += cand_cat[c] != job_cat[j]
        by_split.setdefault(split, {}).setdefault(label, 0)
        by_split[split][label] += 1
    info = {label: {"pairs": n, "different_category_share": round(d / n, 3)} for label, (n, d) in cross.items()}
    info["by_split"] = by_split
    return out, info


def build_skill_spans(rng):
    # human labelled skill and knowledge spans in job ad sentences, official splits are kept
    out, stats = [], {}
    for name, split in [("train", "train"), ("dev", "validation"), ("test", "test")]:
        # one json object per line
        rows = [json.loads(line) for line in open(RAW / f"jjzha__skillspan/{name}.json") if line.strip()]
        labelled, empty = [], []
        for r in rows:
            tokens = r["tokens"]
            # very short sentences are headers, very long ones are lists that do not fit the window
            if len(tokens) < 5 or len(tokens) > 100:
                continue

            def spans(tags):
                found, current = [], []
                for token, tag in zip(tokens, tags):
                    if tag == "B":
                        if current:
                            found.append(current)
                        current = [token]
                    elif tag == "I" and current:
                        current.append(token)
                    else:
                        if current:
                            found.append(current)
                        current = []
                if current:
                    found.append(current)
                return [detok(" ".join(x)) for x in found]

            skills, knowledge = spans(r["tags_skill"]), spans(r["tags_knowledge"])
            item = (detok(" ".join(tokens)), skills, knowledge)
            (labelled if skills or knowledge else empty).append(item)
        # sentences without any span are the majority, keep some so the model learns to say nothing
        keep_empty = int(0.3 * len(labelled))
        picked = [empty[i] for i in rng.permutation(len(empty))[:keep_empty]]
        stats[name] = {"sentences": len(rows), "with_span": len(labelled), "without_span_kept": len(picked)}
        for text, skills, knowledge in labelled + picked:
            user = (
                "Find the skills and the knowledge areas mentioned in this job ad sentence. "
                "Answer with JSON keys skills and knowledge, each a list of phrases copied from the sentence. "
                "Use empty lists if there are none.\n\nSentence:\n" + text
            )
            out.append(example("skill_extraction", "jjzha/skillspan", user, json.dumps({"skills": skills, "knowledge": knowledge}, ensure_ascii=False), split=split))
    return out, stats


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
            out.append(example("career_qa", source, q, a, group="qa:" + q.lower()))
    return out


# ---- cleaning ----


def finish(task, items):
    # drop broken rows, repeats and inputs that have two different answers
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


def main():
    INTERIM.mkdir(parents=True, exist_ok=True)
    # remove files from older runs so a dropped task does not stay behind
    for old in INTERIM.glob("*.jsonl"):
        old.unlink()
    rng = np.random.default_rng(SEED)

    job_df = pd.read_csv(NONAME / "job.csv", usecols=["job_id", "job_title", "job_description", "clean_skills_json"])
    job_items, job_info = build_job_skills(job_df)
    matching_items, matching_info = build_matching(rng)
    span_items, span_info = build_skill_spans(rng)

    stats = {
        "resume_to_profile": finish("resume_to_profile", build_profiles()),
        "resume_to_skill_area": finish("resume_to_skill_area", build_candidate_cvs()),
        "job_to_skills": finish("job_to_skills", job_items),
        "resume_job_matching": finish("resume_job_matching", matching_items),
        "skill_extraction": finish("skill_extraction", span_items),
        "career_qa": finish("career_qa", build_qa()),
    }
    stats["details"] = {"job_to_skills": job_info, "matching_pairs_built": matching_info, "skillspan": span_info}
    (INTERIM / "pools.json").write_text(json.dumps(POOLS))
    (MANIFESTS / "prepare_stats.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
