import json
import time
import urllib.request
from collections import Counter
from pathlib import Path

from prompt import render

HERE = Path(__file__).resolve().parent
STORED = HERE.parent / "evaluation/result/test/predictions/resume_test.jsonl"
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
same, scores, speed = 0, [], []
for r in rows:
    out = generate(r["user"], r["task"])
    text = out["response"].strip()
    same += text == r["pred"].strip()
    scores.append(overlap(text, r["pred"]))
    speed.append(out["eval_count"] / (out["eval_duration"] / 1e9))
    print(r["task"], r["id"], round(scores[-1], 3), round(speed[-1], 1), "tokens per second", flush=True)

print("answers:", len(rows), "| identical to the fp16 answer:", same, "| mean word overlap:", round(sum(scores) / len(scores), 3), "| mean speed:", round(sum(speed) / len(speed), 1), "tokens per second")
