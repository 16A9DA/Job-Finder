import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import INTERIM, MANIFESTS

OUT = MANIFESTS / "audit"

SECTIONS = {
    "summary": r"\b(summary|objective|profile|about me)\b",
    "experience": r"\b(experience|employment|work history)\b",
    "education": r"\b(education|university|college|degree)\b",
    "skills": r"\b(skills|technologies|tech stack)\b",
}
ACTION_VERBS = set("""
achieved analysed analyzed automated built collaborated configured coordinated created delivered deployed
designed developed directed drove enhanced established executed generated implemented improved increased
integrated introduced launched led maintained managed mentored migrated modelled modeled negotiated
optimised optimized organised organized planned reduced refactored resolved scaled streamlined supervised
tested trained wrote
""".split())
FILLER = [
    "responsible for", "hard working", "hardworking", "team player", "detail oriented", "detail-oriented",
    "results oriented", "results-oriented", "go-getter", "self-motivated", "fast learner", "quick learner",
]
METRIC = re.compile(
    r"\d+(?:[.,]\d+)?\s?(?:%|k\b|m\b|\+)|[$€£]\s?\d|\b\d{2,}\s+(?:users|clients|customers|projects|members|people|employees|requests|services|engineers)\b",
    re.I,
)
FIRST_PERSON = re.compile(r"\b(i|my|me|myself)\b", re.I)
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
WORD = re.compile(r"[A-Za-z][A-Za-z'+#.-]*")


def features(text):
    low = text.lower()
    words = [w.lower() for w in WORD.findall(text)]
    n = len(words)
    sections = {k: bool(re.search(p, low)) for k, p in SECTIONS.items()}
    metrics = len(METRIC.findall(text))
    verbs = sum(1 for w in words if w in ACTION_VERBS)
    first = len(FIRST_PERSON.findall(text))
    filler = sum(low.count(p) for p in FILLER)
    years = len(YEAR.findall(text))
    parts = {
        "length": 1.0 if 150 <= n <= 1200 else 0.0,
        "sections": sum(sections.values()) / len(sections),
        "metrics": min(metrics / 3, 1.0),
        "action_verbs": min(verbs / 5, 1.0),
        "no_first_person": 1.0 if first <= 2 else 0.0,
        "no_filler": 1.0 if filler < 2 else 0.0,
        "dates": 1.0 if years >= 2 else 0.0,
    }
    return {"words": n, "score": round(sum(parts.values()) / len(parts), 3), "parts": parts}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pool = json.load(open(INTERIM / "pools.json"))["resume"]

    source = {}
    for path in sorted(INTERIM.glob("*.jsonl")):
        for line in open(path):
            r = json.loads(line)
            if r["resume_key"]:
                source.setdefault(r["resume_key"], r["source"])

    scored = {k: features(t) for k, t in pool.items()}
    by_source = defaultdict(list)
    for k in scored:
        by_source[source.get(k, "unknown")].append(k)

    result = {"resumes": len(scored), "sources": {}}
    for name, keys in sorted(by_source.items()):
        s = np.array([scored[k]["score"] for k in keys])
        w = np.array([scored[k]["words"] for k in keys])
        parts = {p: round(float(np.mean([scored[k]["parts"][p] for k in keys])), 3) for p in scored[keys[0]]["parts"]}
        result["sources"][name] = {
            "n": len(keys),
            "score_mean": round(float(s.mean()), 3),
            "score_percentiles": {str(q): round(float(np.percentile(s, q)), 3) for q in (10, 25, 50, 75, 90)},
            "share_at_least_0.7": round(float((s >= 0.7).mean()), 3),
            "median_words": int(np.median(w)),
            "component_means": parts,
        }

    # a length bias would show as a score that only follows the word count
    all_s = np.array([f["score"] for f in scored.values()])
    all_w = np.array([f["words"] for f in scored.values()])
    result["score_vs_words_correlation"] = round(float(np.corrcoef(all_s, all_w)[0, 1]), 3)

    order = sorted(scored, key=lambda k: scored[k]["score"])
    pick = lambda keys: [{"source": source.get(k, "unknown"), **scored[k], "text": pool[k][:1200]} for k in keys]
    examples = {
        "top": pick(order[-15:][::-1]),
        "middle": pick(order[len(order) // 2 - 7 : len(order) // 2 + 8]),
        "bottom": pick(order[:15]),
    }

    json.dump(result, open(OUT / "resume_quality.json", "w"), indent=1)
    json.dump(examples, open(OUT / "resume_quality_examples.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
