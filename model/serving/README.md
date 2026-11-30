# Serving

Runs the fine-tuned model on a local machine through Ollama. The adapter of `../training/result/full/adapter/` is merged into Qwen3-1.7B, converted to a quantized GGUF file (8 bit) and registered as the Ollama model `qwen3-career`.

## Contents

| File | Purpose |
| --- | --- |
| `prompt.py` | Builds the chat prompt in the format of training and evaluation. A test compares it with every stored evaluation prompt. |
| `merge_adapter.py` | Merges the adapter into the base model. Checks the SHA-256 fingerprint of the adapter first. |
| `build_gguf.sh` | Converts the merged model with `llama.cpp` in a separate virtual environment (`build/venv`), because the converter needs transformers 4, and creates the Ollama model with the `Modelfile`. The tokenizer files are taken from the base model. |
| `Modelfile` | Ollama definition. The template passes the prompt unchanged, so the format is the one built by `prompt.py`. Greedy decoding. |
| `check_ollama.py` | Answers the 180 stored test prompts of the resume tasks through Ollama and scores the answers with the rule checks of `../../orchestrator/guardrails.py`. Reports, per task, the valid share and the invented facts next to the evaluated fp16 model, plus identical answers, word overlap and speed. The answers are saved to `build/ollama_answers.jsonl`. |

## Setup

```bash
pip install torch transformers peft
python model/serving/merge_adapter.py
bash model/serving/build_gguf.sh
ollama run qwen3-career
```

The merge downloads the base model (about 3.4 GB) and writes the merged weights to `build/`. The conversion clones `llama.cpp` and creates a virtual environment in `build/`, so the packages of the main environment are not changed. Both folders are ignored by git. The GGUF file is about 1.8 GB.

## Calling the model

Prompts are sent in raw mode, so Ollama adds no template of its own.

```python
import json, urllib.request
from prompt import render

body = {"model": "qwen3-career", "prompt": render("Write a professional summary ..."), "raw": True, "stream": False, "options": {"temperature": 0}}
request = urllib.request.Request("http://localhost:11434/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
print(json.load(urllib.request.urlopen(request))["response"])
```

## Check of the conversion

Quantization changes the weights slightly, so single words differ from the fp16 answers and later words follow. Identical text is therefore a strict measure. The decisive measure is the share of answers that pass the rule checks of the evaluation. The result is recorded in this file after the run.
