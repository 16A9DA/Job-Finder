import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import EMAIL, MANIFESTS, PROCESSED, SOCIAL

OUT = MANIFESTS / "audit"
SPLITS = ["train", "validation", "test"]
URL_ANY_CASE = re.compile(r"(?i)(?:https?://|www\.)\S+")
TEN_DIGITS = re.compile(r"(?<!\d)\d{10}(?!\d)")
PLACEHOLDER = re.compile(r"\[(?:EMAIL|PHONE|URL)\]")


def load(split):
    return [json.loads(line) for line in open(PROCESSED / f"{split}.jsonl")]


def dist(labels, keep=12):
    c = Counter(labels)
    n = sum(c.values())
    top = c.most_common(1)[0]
    return {
        "classes": len(c), "majority": top[0], "majority_share": round(top[1] / n, 3),
        "smallest": min(c.values()), "largest": max(c.values()),
        "top": dict(c.most_common(keep)),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {s: load(s) for s in SPLITS}
    by = {s: {} for s in SPLITS}
    for s in SPLITS:
        for r in data[s]:
            by[s].setdefault(r["task"], []).append(r)
    ans = lambda r: r["messages"][2]["content"]
    usr = lambda r: r["messages"][1]["content"]
    out = {}

    # matching labels, including how many examples each split has per label
    fit = {s: [json.loads(ans(r))["fit"] for r in by[s]["resume_job_matching"]] for s in SPLITS}
    out["matching_fit"] = {s: dict(Counter(fit[s])) for s in SPLITS}
    out["matching_fit_majority_share"] = {s: round(Counter(fit[s]).most_common(1)[0][1] / len(fit[s]), 3) for s in SPLITS}

    # skill extraction: how much is empty, how long, and is every phrase really in the sentence
    ex = {}
    for s in SPLITS:
        rows = [(usr(r).split("Sentence:\n", 1)[1], json.loads(ans(r))) for r in by[s]["skill_extraction"]]
        empty = sum(1 for _, a in rows if not a["skills"] and not a["knowledge"])
        phrases = [p for _, a in rows for p in a["skills"] + a["knowledge"]]
        missing = sum(1 for t, a in rows for p in a["skills"] + a["knowledge"] if p not in t)
        ex[s] = {
            "examples": len(rows), "empty_share": round(empty / len(rows), 3),
            "skill_phrases": sum(len(a["skills"]) for _, a in rows), "knowledge_phrases": sum(len(a["knowledge"]) for _, a in rows),
            "phrases_not_found_in_sentence": missing,
            "median_phrase_words": int(np.median([len(p.split()) for p in phrases])) if phrases else 0,
        }
    out["skill_extraction"] = ex

    # skill area from real cv: label balance and the baseline of always guessing the majority
    area = {s: [json.loads(ans(r)) for r in by[s]["resume_to_skill_area"]] for s in SPLITS}
    out["skill_area_main_skill"] = {s: dist([a["main_skill"] for a in area[s]]) for s in SPLITS}
    out["skill_area_years"] = {s: dist([str(a["experience_years"]) for a in area[s]], 14) for s in SPLITS}

    # job skills: the two kinds of target
    lists = {s: [json.loads(ans(r)) for r in by[s]["job_to_skills"]] for s in SPLITS}
    out["job_to_skills"] = {}
    for s in SPLITS:
        skill_lists = [a for a in lists[s] if isinstance(a, list)]
        djinni = [a for a in lists[s] if isinstance(a, dict)]
        out["job_to_skills"][s] = {
            "list_examples": len(skill_lists), "main_skill_examples": len(djinni),
            "skills_per_list_median": int(np.median([len(a) for a in skill_lists])) if skill_lists else 0,
            "main_skill": dist([a["main_skill"] for a in djinni]),
        }
    # check that every target skill is written in the shown text (it should be by construction)
    norm = lambda t: " " + re.sub(r"[^a-z0-9+#]+", " ", t.lower()).strip() + " "
    unsupported = total = 0
    for r in by["train"]["job_to_skills"]:
        a = json.loads(ans(r))
        if isinstance(a, list):
            text = norm(usr(r))
            for x in a:
                total += 1
                unsupported += norm(x) not in text
    out["job_to_skills"]["target_skills_not_in_text_train"] = {"checked": total, "not_found": unsupported}

    prof = by["train"]["resume_to_profile"]
    inside = empty_edu = empty_titles = 0
    for r in prof:
        a, u = json.loads(ans(r)), usr(r).lower()
        inside += all(sk.lower() in u for sk in a["skills"])
        empty_edu += not a["education"]
        empty_titles += not a["job_titles"]
    out["profile_train"] = {"examples": len(prof), "all_skills_literally_in_input": round(inside / len(prof), 3), "no_education": round(empty_edu / len(prof), 3), "no_job_title": round(empty_titles / len(prof), 3)}

    qa = [ans(r) for r in by["train"]["career_qa"]]
    out["career_qa_train"] = {"examples": len(qa), "unique_answers": len(set(qa)), "median_answer_chars": int(np.median([len(a) for a in qa])), "answers_over_300_chars": sum(1 for a in qa if len(a) > 300)}

    # generic checks on every example
    flags, left = Counter(), Counter()
    for s in SPLITS:
        for r in data[s]:
            u, task = usr(r), r["task"]
            body = PLACEHOLDER.sub("", u)
            if task not in ("career_qa", "skill_extraction") and len(u) < 150:
                flags["input_under_150_chars"] += 1
            letters = [c for c in body if c.isalpha()]
            if letters and sum(1 for c in letters if ord(c) > 127) / len(letters) > 0.1:
                flags["over_10_percent_non_ascii_letters"] += 1
            if letters and sum(1 for c in letters if c.isupper()) / len(letters) > 0.8 and task in ("job_to_skills", "resume_job_matching"):
                flags["job_or_resume_text_mostly_uppercase"] += 1
            if re.search(r"&nbsp;|&amp;|<[a-z/][^>]*>", body):
                flags["html_leftovers"] += 1
            if len(u) >= 1990:
                flags[f"prompt_at_least_1990_chars|{task}"] += 1
            left["emails"] += len(EMAIL.findall(u))
            left["urls_any_case"] += len(URL_ANY_CASE.findall(body))
            left["ten_digit_numbers"] += len(TEN_DIGITS.findall(body))
            if task in ("resume_to_skill_area", "resume_to_profile", "resume_job_matching"):
                left["social_handle_words_in_resumes"] += len(SOCIAL.findall(body))
            left["placeholders_EMAIL_PHONE_URL"] += len(PLACEHOLDER.findall(u))
    out["flags_all_splits"] = dict(flags)
    out["left_after_scrub"] = dict(left)

    (OUT / "quality.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1)[:7000])


if __name__ == "__main__":
    main()
