import json
from collections import Counter, defaultdict

from common import INTERIM, MANIFESTS, PROCESSED, SYSTEM, bucket

SPLITS = ["train", "validation", "test"]


def split_name(group):
    # 80 percent train, 10 percent validation, 10 percent test
    b = bucket(group)
    return "train" if b < 80 else "validation" if b < 90 else "test"


def main():
    data = {name: [] for name in SPLITS}
    for path in sorted(INTERIM.glob("*.jsonl")):
        for line in open(path):
            x = json.loads(line)
            data[split_name(x["group"])].append(x)

    # same text can come from different groups (copied job posts), so remove it from the bigger split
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

    # check: no group and no user text sits in two splits
    groups, users = defaultdict(set), defaultdict(set)
    for name in SPLITS:
        for x in data[name]:
            groups[x["group"]].add(name)
            users[x["user"]].add(name)
    leaks = {
        "groups_in_many_splits": sum(len(v) > 1 for v in groups.values()),
        "user_texts_in_many_splits": sum(len(v) > 1 for v in users.values()),
    }
    assert not any(leaks.values()), leaks

    stats = {"removed_for_overlap": dict(removed), "leakage_check": leaks, "splits": {}}
    for name in SPLITS:
        rows = data[name]
        with open(PROCESSED / f"{name}.jsonl", "w") as f:
            for x in rows:
                messages = [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": x["user"]},
                    {"role": "assistant", "content": x["assistant"]},
                ]
                f.write(json.dumps({"task": x["task"], "source": x["source"], "messages": messages}, ensure_ascii=False) + "\n")

        # rough token count: about 4 characters per token
        sizes = sorted((len(x["user"]) + len(x["assistant"])) // 4 for x in rows)
        stats["splits"][name] = {
            "examples": len(rows),
            "by_task": dict(Counter(x["task"] for x in rows)),
            "approx_tokens_median": sizes[len(sizes) // 2],
            "approx_tokens_p95": sizes[int(len(sizes) * 0.95)],
            "approx_tokens_max": sizes[-1],
        }
        print(name, stats["splits"][name]["examples"], stats["splits"][name]["by_task"])

    (MANIFESTS / "processed_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print("overlap removed:", dict(removed), "| leakage:", leaks)


if __name__ == "__main__":
    main()
