import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import PROCESSED

# longest answer we allow per task, in new tokens
MAX_NEW = {
    "resume_job_matching": 20,
    "resume_to_skill_area": 40,
    "job_to_skills": 100,
    "resume_to_profile": 160,
    "skill_extraction": 200,
    "career_qa": 160,
}


def sample(split, per_task, seed):
    # same rows every time for the same seed, so base model and tuned model are scored on the same examples
    by_task = defaultdict(list)
    for line in open(PROCESSED / f"{split}.jsonl"):
        r = json.loads(line)
        by_task[r["task"]].append(r)
    rng = random.Random(seed)
    rows = []
    for task in sorted(by_task):
        items = by_task[task]
        rows += rng.sample(items, min(per_task, len(items))) if per_task else items
    return rows


def prompt_text(tokenizer, row):
    # same template flag as in training: no thinking block
    return tokenizer.apply_chat_template(row["messages"][:2], tokenize=False, add_generation_prompt=True, enable_thinking=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--per-task", type=int, default=200, help="0 means all examples")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--adapter", default=None, help="folder of a trained LoRA adapter, for the tuned model later")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--dry-run", action="store_true", help="build prompts and count tokens, do not load the model")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    rows = sample(args.split, args.per_task, args.seed)
    prompts = [prompt_text(tok, r) for r in rows]
    lengths = [len(x) for x in tok(prompts, add_special_tokens=False)["input_ids"]]
    print(f"{len(rows)} examples, prompt tokens: mean {sum(lengths) / len(lengths):.0f}, max {max(lengths)}")
    if args.dry_run:
        for task in sorted(MAX_NEW):
            n = sum(1 for r in rows if r["task"] == task)
            print(f"  {task}: {n}")
        return

    import torch
    from transformers import AutoModelForCausalLM

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    # the T4 has no bfloat16, so use float16 on gpu, float32 on cpu
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    print("device", device, "dtype", dtype)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # rows already in the output file are skipped, so a stopped run can continue
    done = set()
    if out_path.exists():
        done = {json.loads(line)["prompt"] for line in open(out_path)}
    todo = [(r, p, n) for r, p, n in zip(rows, prompts, lengths) if p not in done]
    print(len(done), "already done,", len(todo), "to do")

    start = time.time()
    with open(out_path, "a") as f:
        # group by task so one batch has one answer length limit, longest first so padding stays small
        for task in sorted(MAX_NEW):
            items = sorted((t for t in todo if t[0]["task"] == task), key=lambda t: -t[2])
            for i in range(0, len(items), args.batch):
                batch = items[i : i + args.batch]
                enc = tok([p for _, p, _ in batch], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                with torch.no_grad():
                    gen = model.generate(**enc, max_new_tokens=MAX_NEW[task], do_sample=False, pad_token_id=tok.pad_token_id)
                texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
                for (row, prompt, _), text in zip(batch, texts):
                    f.write(json.dumps({"task": task, "source": row["source"], "prompt": prompt, "gold": row["messages"][2]["content"], "pred": text}, ensure_ascii=False) + "\n")
                f.flush()
                print(f"{task} {i + len(batch)}/{len(items)}  {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
