import json
import re
import sys
from collections import Counter, defaultdict

FIT_LABELS = {"no_fit", "weak_fit", "medium_fit", "strong_fit"}


def parse(text):
    # takes the first json value in the model output, ignoring a think block and code fences
    text = re.sub(r"(?s)<think>.*?</think>", "", str(text)).strip()
    text = re.sub(r"```(?:json)?", "", text).strip()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                return json.JSONDecoder().raw_decode(text[i:])[0]
            except ValueError:
                continue
    return None


def norm(phrase):
    return re.sub(r"[^a-z0-9+#]+", " ", str(phrase).lower()).strip()


def as_set(items):
    # list of phrases -> set of normalised phrases, anything else counts as empty
    if not isinstance(items, list):
        return set()
    return {norm(x) for x in items if isinstance(x, (str, int, float)) and norm(x)}


class Counts:
    # micro precision, recall and f1 over many examples
    def __init__(self):
        self.tp = self.fp = self.fn = 0

    def add(self, gold, pred):
        self.tp += len(gold & pred)
        self.fp += len(pred - gold)
        self.fn += len(gold - pred)

    def result(self):
        p = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        r = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}


def share(hits, n):
    return round(hits / n, 4) if n else None


def score_matching(rows):
    n = len(rows)
    invalid = acc4 = acc3 = binary = 0
    no_fit_hit = no_fit_pred = no_fit_gold = 0
    merge = lambda x: "medium_fit" if x == "strong_fit" else x
    for gold, pred in rows:
        g = json.loads(gold)["fit"]
        p = parse(pred)
        p = p.get("fit") if isinstance(p, dict) else None
        if p not in FIT_LABELS:
            invalid += 1
            p = None
        acc4 += p == g
        acc3 += p is not None and merge(p) == merge(g)
        binary += p is not None and (p == "no_fit") == (g == "no_fit")
        no_fit_gold += g == "no_fit"
        no_fit_pred += p == "no_fit"
        no_fit_hit += p == "no_fit" and g == "no_fit"
    return {
        "examples": n, "invalid_output": share(invalid, n),
        "accuracy_4_labels": share(acc4, n),
        "accuracy_3_labels_strong_merged_into_medium": share(acc3, n),
        "fit_vs_no_fit_accuracy": share(binary, n),
        "no_fit_precision": share(no_fit_hit, no_fit_pred), "no_fit_recall": share(no_fit_hit, no_fit_gold),
    }


def score_skill_extraction(rows):
    n = len(rows)
    both, skills, knowledge = Counts(), Counts(), Counts()
    invalid = exact = empty_gold = empty_ok = 0
    for gold, pred in rows:
        g = json.loads(gold)
        p = parse(pred)
        if not isinstance(p, dict):
            invalid += 1
            p = {}
        gs, gk = as_set(g["skills"]), as_set(g["knowledge"])
        ps, pk = as_set(p.get("skills")), as_set(p.get("knowledge"))
        skills.add(gs, ps)
        knowledge.add(gk, pk)
        both.add(gs | gk, ps | pk)
        exact += (gs | gk) == (ps | pk)
        if not gs and not gk:
            empty_gold += 1
            empty_ok += not ps and not pk
    return {
        "examples": n, "invalid_output": share(invalid, n),
        "phrases_skills_and_knowledge": both.result(), "skills_only": skills.result(), "knowledge_only": knowledge.result(),
        "whole_example_exact": share(exact, n), "empty_answers_predicted_empty": share(empty_ok, empty_gold),
    }


def score_profile(rows):
    n = len(rows)
    fields = {k: Counts() for k in ("job_titles", "skills", "education")}
    invalid = exact = 0
    for gold, pred in rows:
        g = json.loads(gold)
        p = parse(pred)
        if not isinstance(p, dict):
            invalid += 1
            p = {}
        same = True
        for k, c in fields.items():
            gs, ps = as_set(g[k]), as_set(p.get(k))
            c.add(gs, ps)
            same &= gs == ps
        exact += same
    return {"examples": n, "invalid_output": share(invalid, n), "whole_example_exact": share(exact, n), **{k: c.result() for k, c in fields.items()}}


def score_skill_area(rows):
    n = len(rows)
    invalid = skill = years = near = 0
    for gold, pred in rows:
        g = json.loads(gold)
        p = parse(pred)
        if not isinstance(p, dict):
            invalid += 1
            p = {}
        skill += norm(p.get("main_skill", "")) == norm(g["main_skill"])
        try:
            diff = abs(float(p.get("experience_years")) - float(g["experience_years"]))
        except (TypeError, ValueError):
            diff = None
        years += diff == 0
        near += diff is not None and diff <= 1
    return {"examples": n, "invalid_output": share(invalid, n), "main_skill_exact": share(skill, n), "years_exact": share(years, n), "years_within_1": share(near, n)}


def score_job_skills(rows):
    # two kinds of answer share this task, so they are scored apart
    lists = [(g, p) for g, p in rows if isinstance(json.loads(g), list)]
    titles = [(g, p) for g, p in rows if isinstance(json.loads(g), dict)]
    out = {"examples": len(rows)}
    c, invalid = Counts(), 0
    for gold, pred in lists:
        p = parse(pred)
        invalid += not isinstance(p, list)
        c.add(as_set(json.loads(gold)), as_set(p))
    out["skill_lists"] = {"examples": len(lists), "invalid_output": share(invalid, len(lists)), **c.result()}
    invalid = skill = title = 0
    for gold, pred in titles:
        g = json.loads(gold)
        p = parse(pred)
        if not isinstance(p, dict):
            invalid += 1
            p = {}
        skill += norm(p.get("main_skill", "")) == norm(g["main_skill"])
        title += norm(p.get("job_title", "")) == norm(g["job_title"])
    out["title_and_main_skill"] = {"examples": len(titles), "invalid_output": share(invalid, len(titles)), "main_skill_exact": share(skill, len(titles)), "job_title_exact": share(title, len(titles))}
    return out


def score_qa(rows):
    # no real automatic score exists for advice, this word overlap is only a rough signal
    f1s, lengths = [], []
    for gold, pred in rows:
        g, p = norm(gold).split(), norm(pred).split()
        common = sum((Counter(g) & Counter(p)).values())
        f1s.append(2 * common / (len(g) + len(p)) if g and p else 0.0)
        lengths.append(len(p) / max(len(g), 1))
    n = len(rows)
    return {"examples": n, "word_overlap_f1_rough": round(sum(f1s) / n, 4), "answer_length_vs_reference": round(sum(lengths) / n, 2), "note": "read samples by hand"}


SCORERS = {
    "resume_job_matching": score_matching,
    "skill_extraction": score_skill_extraction,
    "resume_to_profile": score_profile,
    "resume_to_skill_area": score_skill_area,
    "job_to_skills": score_job_skills,
    "career_qa": score_qa,
}


def score_all(records):
    # records: dicts with task, gold, pred
    by_task = defaultdict(list)
    for r in records:
        by_task[r["task"]].append((r["gold"], r["pred"]))
    return {task: SCORERS[task](rows) for task, rows in sorted(by_task.items())}


if __name__ == "__main__":
    records = [json.loads(line) for line in open(sys.argv[1])]
    result = json.dumps(score_all(records), indent=1)
    print(result)
    # optional second argument: where to save the scores
    if len(sys.argv) > 2:
        open(sys.argv[2], "w").write(result + "\n")
