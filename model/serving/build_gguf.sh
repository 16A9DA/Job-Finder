#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
[ -d build/llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp build/llama.cpp

# the converter needs transformers 4, so it runs in its own environment
[ -d build/venv ] || python3 -m venv build/venv
build/venv/bin/pip install -q -r build/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt huggingface_hub

# the tokenizer of the base model is unchanged by training, and its files can be read by transformers 4
build/venv/bin/python - <<'PY'
import shutil

from huggingface_hub import hf_hub_download

for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
    shutil.copy(hf_hub_download("Qwen/Qwen3-1.7B", name), f"build/merged/{name}")
PY

build/venv/bin/python build/llama.cpp/convert_hf_to_gguf.py build/merged --outfile build/qwen3-career-q8_0.gguf --outtype q8_0
ollama create qwen3-career -f Modelfile
