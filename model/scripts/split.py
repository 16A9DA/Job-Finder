import json
from collections import Counter, defaultdict

from common import INTERIM, MANIFESTS, PROCESSED, SYSTEM, clusters, split_name

SPLITS = ["train", "validation", "test"]


def main():
    rows = []
    for path in sorted(INTERIM.glob("*.jsonl")):
        rows += [json.loads(line) for line in open(path)]

    # near copies of a resume or of a job text are one group, so they stay in one split
    pools = json.load(open(INTERIM / "pools.json"))
    used = {"resume": {x["resume_key"] for x in rows if x["resume_key"]}, "job": {x["job_key"] for x in rows if x["job_key"]}}
    resume_texts = {k: v for k, v in pools["resume"].items() if k in used["resume"]}
    job_texts = {k: v for k, v in pools["job"].items() if k in used["job"]}
    resume_group = clusters(resume_texts, 0.9)
    job_group = clusters(job_texts, 0.9)
    merged = {
        "resume_texts": len(resume_texts), "resume_groups": len(set(resume_group.values())),
        "job_texts": len(job_texts), "job_groups": len(set(job_group.values())),
    }

    data = {name: [] for name in SPLITS}
    dropped = Counter()
    for x in rows:
        nodes = []
        if x["resume_key"]:
            nodes.append("r:" + resume_group[x["resume_key"]])
        if x["job_key"]:
            nodes.append("j:" + job_group[x["job_key"]])
        if x["group"]:
            nodes.append("g:" + x["group"])
        x["nodes"] = nodes
        if x["fixed_split"]:
            splits = {x["fixed_split"]}
        else:
            splits = {split_name(n) for n in nodes}
        # a resume job pair is only kept when the resume group and the job group fall in the same split
        if len(splits) != 1:
            dropped[x["task"]] += 1
            continue
        data[splits.pop()].append(x)

    # the same input text can come from different groups, remove it from the bigger split
    test_users = {x["user"] for x in data["test"]}
    val_users = {x["user"] for x in data["validation"]}
    removed = Counter()
    for x in data["train"]:
        if x["user"] in test_users or x["user"] in val_users:
            removed["train"] += 1
    for x in data["validation"]:
        if x["user"] in test_users:
            removed["validation"] += 1
    data["train"] = [x for x in data["train"] if x["user"] not in test_users | val_users]
    data["validation"] = [x for x in data["validation"] if x["user"] not in test_users]

    # check: no resume group, job group, question or input text sits in two splits
    seen = defaultdict(set)
    for name in SPLITS:
        for x in data[name]:
            for n in x["nodes"]:
                seen[n].add(name)
            seen["u:" + x["user"]].add(name)
    leaks = {kind: sum(1 for k, v in seen.items() if k.startswith(p) and len(v) > 1) for kind, p in
             [("resume_groups_in_many_splits", "r:"), ("job_groups_in_many_splits", "j:"), ("questions_in_many_splits", "g:"), ("user_texts_in_many_splits", "u:")]}
    assert not any(leaks.values()), leaks

    stats = {"groups": merged, "dropped_cross_split_pairs": dict(dropped), "removed_for_overlap": dict(removed), "leakage_check": leaks, "splits": {}}
    for name in SPLITS:
        items = data[name]
        with open(PROCESSED / f"{name}.jsonl", "w") as f:
            for x in items:
                messages = [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": x["user"]},
                    {"role": "assistant", "content": x["assistant"]},
                ]
                f.write(json.dumps({"task": x["task"], "source": x["source"], "messages": messages}, ensure_ascii=False) + "\n")

        # rough token count: about 4 characters per token, real counts are in the audit
        sizes = sorted((len(x["user"]) + len(x["assistant"])) // 4 for x in items)
        stats["splits"][name] = {
            "examples": len(items),
            "by_task": dict(Counter(x["task"] for x in items)),
            "approx_tokens_median": sizes[len(sizes) // 2],
            "approx_tokens_p95": sizes[int(len(sizes) * 0.95)],
            "approx_tokens_max": sizes[-1],
        }
        print(name, stats["splits"][name]["examples"], stats["splits"][name]["by_task"])

    (MANIFESTS / "processed_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print("groups:", merged)
    print("dropped cross split pairs:", dict(dropped), "| overlap removed:", dict(removed), "| leakage:", leaks)


if __name__ == "__main__":
    main()
