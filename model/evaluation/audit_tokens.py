import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import MANIFESTS, PROCESSED

SPLITS = ["train", "validation", "test"]
OUT = MANIFESTS / "audit"
MODEL = "Qwen/Qwen3-1.7B"
LIMITS = [512, 768, 1024, 2048]


def stats(values):
    a = np.array(values)
    return {
        "n": len(a),
        "mean": round(float(a.mean()), 1),
        "median": int(np.median(a)),
        "p95": int(np.percentile(a, 95)),
        "p99": int(np.percentile(a, 99)),
        "max": int(a.max()),
        "over": {str(n): int((a > n).sum()) for n in LIMITS},
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)

    # look at the real rendered text once, so the format is visible
    sample = json.loads(open(PROCESSED / "validation.jsonl").readline())["messages"]
    sample = [sample[0], {"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]
    rendered = tok.apply_chat_template(sample, tokenize=False)
    prompt_only = tok.apply_chat_template(sample[:2], tokenize=False, add_generation_prompt=True)
    prompt_nothink = tok.apply_chat_template(sample[:2], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    print("rendered full:", repr(rendered))
    print("prompt only :", repr(prompt_only))
    print("prompt nothink:", repr(prompt_nothink))

    total, assistant = defaultdict(list), defaultdict(list)
    for split in SPLITS:
        rows = [json.loads(line) for line in open(PROCESSED / f"{split}.jsonl")]
        full = [tok.apply_chat_template(r["messages"], tokenize=False) for r in rows]
        ids = tok(full, add_special_tokens=False)["input_ids"]
        # prompt side: everything before the answer, the answer tokens are what the loss would train on
        prompts = [tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True) for r in rows]
        p_len = [len(x) for x in tok(prompts, add_special_tokens=False)["input_ids"]]
        for r, x, p in zip(rows, ids, p_len):
            total[(split, r["task"])].append(len(x))
            total[(split, "ALL")].append(len(x))
            assistant[(split, r["task"])].append(len(x) - p)
            assistant[(split, "ALL")].append(len(x) - p)
        print(split, "done", len(rows))

    result = {
        "tokenizer": MODEL,
        "rendered_example": rendered,
        "generation_prompt_default": prompt_only,
        "generation_prompt_enable_thinking_false": prompt_nothink,
        "total_tokens": {f"{s}|{t}": stats(v) for (s, t), v in sorted(total.items())},
        "answer_tokens": {f"{s}|{t}": stats(v) for (s, t), v in sorted(assistant.items())},
    }
    (OUT / "tokens.json").write_text(json.dumps(result, indent=2) + "\n")

    for key in sorted(k for k in result["total_tokens"] if k.startswith("train")):
        t, a = result["total_tokens"][key], result["answer_tokens"][key]
        print(f"{key:30} total med/p95/p99/max {t['median']}/{t['p95']}/{t['p99']}/{t['max']} over1024={t['over']['1024']} | answer med/max {a['median']}/{a['max']}")


if __name__ == "__main__":
    main()
