import json
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from orchestrator.guardrails import check_text
from prompt import render

STORED = HERE.parent / "evaluation/result/test/predictions/resume_test.jsonl"
SCORES = HERE.parent / "evaluation/result/test/scores/test_scores.json"
OUT = HERE / "build/ollama_answers.jsonl"
URL = "http://localhost:11434/api/generate"
MODEL = "qwen3-career"
MAX_NEW = {"resume_generation": 700, "resume_improvement": 700, "profile_summary": 160}


def generate(user, task):
    body = {"model": MODEL, "prompt": render(user), "raw": True, "stream": False, "options": {"temperature": 0, "num_predict": MAX_NEW[task]}}
    request = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def overlap(a, b):
    a, b = Counter(a.lower().split()), Counter(b.lower().split())
    hit = sum((a & b).values())
    return 0.0 if not hit else 2 * hit / (sum(a.values()) + sum(b.values()))


# the stored answers come from the fp16 model that was evaluated, greedy decoding
rows = [json.loads(line) for line in open(STORED)]
rows = [r for r in rows if r["model"] == "tuned"]
fp16 = json.load(open(SCORES))["resume_tasks"]["tuned"]
stats = defaultdict(lambda: {"n": 0, "same": 0, "overlap": 0.0, "valid": 0, "invented": 0, "tokens": 0, "seconds": 0.0})
OUT.parent.mkdir(exist_ok=True)
with open(OUT, "w") as f:
    for r in rows:
        out = generate(r["user"], r["task"])
        text = out["response"].strip()
        cut = out.get("done_reason") == "length"
        reasons = check_text(r["task"], text, r["user"], cut)
        s = stats[r["task"]]
        s["n"] += 1
        s["same"] += text == r["pred"].strip()
        s["overlap"] += overlap(text, r["pred"])
        s["valid"] += not reasons
        s["invented"] += "invented" in reasons
        s["tokens"] += out["eval_count"]
        s["seconds"] += out["eval_duration"] / 1e9
        f.write(json.dumps({"task": r["task"], "id": r["id"], "pred": text, "reasons": reasons}, ensure_ascii=False) + "\n")
        f.flush()
        print(r["task"], r["id"], "valid" if not reasons else reasons, flush=True)

print()
print(f"{'task':22}{'valid q8':>9}{'valid fp16':>11}{'invented q8':>12}{'invented fp16':>14}{'identical':>10}{'overlap':>9}{'tok/s':>7}")
for task, s in stats.items():
    n = s["n"]
    print(f"{task:22}{s['valid'] / n:9.3f}{fp16[task]['valid_share']:11.3f}{s['invented'] / n:12.3f}{fp16[task]['invented_share']:14.3f}{s['same']:7d}/{n:<3d}{s['overlap'] / n:9.3f}{s['tokens'] / s['seconds']:7.1f}")
total = sum(s["n"] for s in stats.values())
print("answers:", total, "| identical to the fp16 answer:", sum(s["same"] for s in stats.values()), "| valid:", sum(s["valid"] for s in stats.values()))
