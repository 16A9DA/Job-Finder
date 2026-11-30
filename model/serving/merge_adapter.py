import argparse
import hashlib
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen3-1.7B"
# fingerprint of the adapter that was evaluated on the test split
ADAPTER_SHA256 = "7af3a6c49972aab775765beaaa6e2c6641218e54b6f68af608b44de361205a42"
HERE = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()
parser.add_argument("--adapter", default=str(HERE.parent / "training/result/full/adapter"))
parser.add_argument("--out", default=str(HERE / "build/merged"))
args = parser.parse_args()

weights = Path(args.adapter) / "adapter_model.safetensors"
digest = hashlib.sha256(weights.read_bytes()).hexdigest()
assert digest == ADAPTER_SHA256, "adapter differs from the evaluated one"

tokenizer = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16)
model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
model.save_pretrained(args.out)
tokenizer.save_pretrained(args.out)
print("merged model saved to", args.out)
