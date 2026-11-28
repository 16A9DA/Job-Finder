import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import MANIFESTS, PROCESSED

OUT = MANIFESTS / "audit"
SPLITS = ["train", "validation", "test"]
URL_ANY_CASE = re.compile(r"(?i)(?:https?://|www\.)\S+")
PHONE_PLAIN = re.compile(r"(?<!\d)\d{10}(?!\d)")
PLACEHOLDER = re.compile(r"\[(?:EMAIL|PHONE|URL)\]")
# resume-atlas lost the @ and the dot, so an email looks like jamesmarcusgmailcom
MAIL_FRAGMENT = re.compile(r"\b[a-z0-9]{3,}(?:gmail|yahoo|hotmail|outlook|aol|icloud|live|msn)com\b")
FAKE_PHONE = re.compile(r"(\d)\1{9}|0123456789|1234567890|1234567899|\d{3}555\d{4}|555\d{7}")


def load(split):
    return [json.loads(line) for line in open(PROCESSED / f"{split}.jsonl")]


def dist(labels):
    c = Counter(labels)
    n = sum(c.values())
    top = c.most_common(1)[0]
    return {"classes": len(c), "majority": top[0], "majority_share": round(top[1] / n, 3), "smallest": min(c.values()), "largest": max(c.values()), "ratio_largest_to_smallest": round(max(c.values()) / min(c.values()), 1), "counts": dict(c.most_common(60))}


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

    # class balance of the classification style tasks
    cat = {s: [ans(r) for r in by[s]["resume_to_category"]] for s in SPLITS}
    out["category"] = {s: dist(cat[s]) for s in SPLITS}
    out["category"]["classes_missing_from_test"] = sorted(set(cat["train"]) - set(cat["test"]))
    out["category"]["classes_missing_from_validation"] = sorted(set(cat["train"]) - set(cat["validation"]))

    fit = {s: [json.loads(ans(r))["fit"] for r in by[s]["resume_job_matching"]] for s in SPLITS}
    out["matching_fit"] = {s: dist(fit[s]) for s in SPLITS}
    pairs = [(json.loads(ans(r))["fit"], json.loads(ans(r))["score"]) for r in by["train"]["resume_job_matching"]]
    out["matching_score_by_fit"] = {l: {"min": min(v for k, v in pairs if k == l), "max": max(v for k, v in pairs if k == l), "mean": round(float(np.mean([v for k, v in pairs if k == l])), 3)} for l in sorted({k for k, _ in pairs})}
    out["matching_all_pairs_positive"] = not any("negative" in f or "no_fit" in f for f in fit["train"])

    skills = {s: [d for d in (json.loads(ans(r)) for r in by[s]["job_to_skills"]) if isinstance(d, dict)] for s in SPLITS}
    out["djinni_main_skill"] = {s: dist([d["main_skill"] for d in skills[s]]) for s in SPLITS}
    for s in SPLITS:
        out["djinni_main_skill"][s].pop("counts")

    gap = {s: [json.loads(ans(r)) for r in by[s]["skills_gap"]] for s in SPLITS}
    g = gap["train"]
    tot = sum(len(x["matched"]) + len(x["missing"]) for x in g)
    out["skills_gap_train"] = {
        "examples": len(g),
        "missing_share_of_all_required_skills": round(sum(len(x["missing"]) for x in g) / tot, 3),
        "examples_with_no_match": round(sum(1 for x in g if not x["matched"]) / len(g), 3),
        "examples_with_everything_matched": round(sum(1 for x in g if not x["missing"]) / len(g), 3),
        "accuracy_of_always_answering_all_missing": round(sum(len(x["missing"]) for x in g) / tot, 3),
    }

    # profile task: is the answer simply copied from the input
    prof = by["train"]["resume_to_profile"]
    inside = total = empty_edu = empty_titles = fresher = 0
    for r in prof:
        a, u = json.loads(ans(r)), usr(r).lower()
        total += 1
        inside += all(sk.lower() in u for sk in a["skills"])
        empty_edu += not a["education"]
        empty_titles += not a["job_titles"]
        fresher += bool(re.search(r"\bat (fresher|unknown|n/a|none)\b", u))
    out["profile_train"] = {"examples": total, "all_skills_literally_in_input": round(inside / total, 3), "no_education": round(empty_edu / total, 3), "no_job_title": round(empty_titles / total, 3), "company_is_fresher_or_unknown": round(fresher / total, 3)}

    # job skills for the nonameee part: are target skills inside the description
    rate = []
    for r in by["train"]["job_to_skills"]:
        a = json.loads(ans(r))
        if isinstance(a, list) and a:
            u = usr(r).lower()
            rate.append(sum(1 for x in a if x.lower() in u) / len(a))
    out["nonameee_job_skills_train"] = {"examples": len(rate), "mean_share_of_target_skills_found_in_text": round(float(np.mean(rate)), 3)}

    # generic low quality checks on every example
    flags = Counter()
    unscrubbed = Counter()
    atlas, atlas_numbers, atlas_frags = Counter(), Counter(), Counter()
    repeated = Counter()
    for s in SPLITS:
        for r in data[s]:
            u, a = usr(r), ans(r)
            body = u
            task = r["task"]
            if task != "career_qa" and len(body) < 150:
                flags["input_under_150_chars"] += 1
            if len(PLACEHOLDER.findall(body)) >= 5:
                flags["five_or_more_placeholders"] += 1
            letters = [c for c in body if c.isalpha()]
            if letters and sum(1 for c in letters if ord(c) > 127) / len(letters) > 0.1:
                flags["over_10_percent_non_ascii_letters"] += 1
            if letters and sum(1 for c in letters if c.isupper()) / len(letters) > 0.8 and task in ("job_to_skills", "resume_job_matching"):
                flags["job_or_resume_text_mostly_uppercase"] += 1
            if re.search(r"&nbsp;|&amp;|<[a-z/][^>]*>", body):
                flags["html_leftovers"] += 1
            if "\\n" in body or "\\r" in body:
                flags["escaped_newline_text"] += 1
            if len(body) >= 1990:
                flags[f"prompt_at_least_1990_chars|{task}"] += 1
            unscrubbed["urls_any_case_left"] += len(URL_ANY_CASE.findall(body.replace("[URL]", "")))
            phones = PHONE_PLAIN.findall(body)
            unscrubbed["ten_digit_numbers_left"] += len(phones)
            if r["source"] == "ahmedheakl/resume-atlas":
                frags = MAIL_FRAGMENT.findall(body)
                atlas["examples"] += 1
                atlas["with_email_fragment"] += bool(frags)
                atlas["with_ten_digit_number"] += bool(phones)
                atlas["with_either"] += bool(frags or phones)
                atlas_numbers.update(phones)
                atlas_frags.update(frags)
            if s == "train" and task in ("career_qa", "job_to_skills"):
                repeated[(task, a)] += 1
    out["flags_all_splits"] = dict(flags)
    out["left_after_scrub"] = dict(unscrubbed)
    out["resume_atlas_contact_leftovers"] = dict(atlas) | {
        "unique_email_fragments": len(atlas_frags),
        "unique_ten_digit_numbers": len(atlas_numbers),
        "numbers_that_look_like_placeholders": sum(1 for p in atlas_numbers if FAKE_PHONE.fullmatch(p)),
        "most_common_numbers": atlas_numbers.most_common(5),
    }
    out["most_repeated_answers_train"] = [{"task": t, "answer": a[:80], "times": n} for (t, a), n in repeated.most_common(6)]

    qa = [ans(r) for r in by["train"]["career_qa"]]
    out["career_qa_train"] = {"examples": len(qa), "unique_answers": len(set(qa)), "median_answer_chars": int(np.median([len(a) for a in qa])), "answers_over_300_chars": sum(1 for a in qa if len(a) > 300)}

    (OUT / "quality.json").write_text(json.dumps(out, indent=2) + "\n")
    short = {k: v for k, v in out.items() if k not in ("category",)}
    print(json.dumps(short, indent=1)[:6000])
    c = out["category"]
    print("category train", {k: v for k, v in c["train"].items() if k != "counts"}, "missing from test", c["classes_missing_from_test"])


if __name__ == "__main__":
    main()
