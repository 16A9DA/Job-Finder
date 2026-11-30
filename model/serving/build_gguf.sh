#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
[ -d build/llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp build/llama.cpp
python3 -m pip install -q -r build/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
python3 build/llama.cpp/convert_hf_to_gguf.py build/merged --outfile build/qwen3-career-q8_0.gguf --outtype q8_0
ollama create qwen3-career -f Modelfile
