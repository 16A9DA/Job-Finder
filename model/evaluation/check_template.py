import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import MANIFESTS, PROCESSED

MODEL = "Qwen/Qwen3-1.7B"
SPLITS = ["train", "validation", "test"]


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    checks, answer_tokens = Counter(), []
    example = {}

    for split in SPLITS:
        rows = [json.loads(line) for line in open(PROCESSED / f"{split}.jsonl")]
        # same template flags we want at training time and at inference time
        full = [tok.apply_chat_template(r["messages"], tokenize=False, enable_thinking=False) for r in rows]
        prompt = [tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
        default_full = [tok.apply_chat_template(r["messages"], tokenize=False) for r in rows]
        ids_full = tok(full, add_special_tokens=False)["input_ids"]
        ids_prompt = tok(prompt, add_special_tokens=False)["input_ids"]

        for r, f, p, d, i_f, i_p in zip(rows, full, prompt, default_full, ids_full, ids_prompt):
            checks["rows"] += 1
            # the training text must begin with exactly what the model sees at inference
            checks["text_starts_with_inference_prompt"] += f.startswith(p)
            checks["token_ids_start_with_prompt_ids"] += i_f[: len(i_p)] == i_p
            # what is left is the answer and the end marker, nothing else
            checks["rest_is_answer_plus_end_marker"] += f[len(p):] == r["messages"][2]["content"] + "<|im_end|>\n"
            checks["same_as_default_template"] += d == f
            answer_tokens.append(len(i_f) - len(i_p))
            example = example or {"prompt_end": p[-60:], "after_prompt": f[len(p):][:80]}

    a = np.array(answer_tokens)
    result = {
        "tokenizer": MODEL,
        "flag": "enable_thinking=False for training text and for inference prompt",
        "checks": dict(checks),
        "loss_tokens_per_example": {"mean": round(float(a.mean()), 1), "median": int(np.median(a)), "max": int(a.max())},
        "example": example,
    }
    (MANIFESTS / "audit" / "template.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
