# Serving

## 1. Introduction

Training runs on Kaggle GPUs, but an application needs the model on an ordinary machine. This folder turns the trained adapter into a single quantized file that runs locally through Ollama, and checks that the conversion keeps the quality of the evaluated model. The application sends its prompts to the local model as shown below.

The adapter `../training/result/full/adapter/` is merged into Qwen3-1.7B, converted to a GGUF file with 8 bit weights (about 1.8 GB) and registered in Ollama as `qwen3-career`.

### Folder structure

| File | Purpose |
| --- | --- |
| `prompt.py` | Builds the chat prompt in the format of training and evaluation. A test compares it with every stored evaluation prompt. |
| `merge_adapter.py` | Merges the adapter into the base model. Checks the SHA-256 fingerprint of the adapter first. |
| `build_gguf.sh` | Converts the merged model with `llama.cpp` in a separate virtual environment (`build/venv`), because the converter needs transformers 4, and creates the Ollama model from `Modelfile`. The tokenizer files are taken from the base model. |
| `Modelfile` | Ollama definition. The template passes the prompt unchanged, so the format is the one built by `prompt.py`. Greedy decoding. |
| `resume_checks.py` | Rule checks for generated resumes and summaries: length, layout, first person, filler, capital-letter lines and facts that are not in the input. They are the checks of the final test and reproduce its stored resume scores. |
| `check_ollama.py` | Answers the 180 stored test prompts of the resume tasks through Ollama and scores the answers with `resume_checks.py`. Reports, per task, the valid share and the invented facts next to the evaluated fp16 model, plus identical answers, word overlap and speed. The answers are saved to `build/ollama_answers.jsonl`. |

`build/` holds the merged weights, `llama.cpp` and the conversion environment. It is ignored by git.

### Creating the local model

```bash
pip install torch transformers peft
python model/serving/merge_adapter.py
bash model/serving/build_gguf.sh
ollama run qwen3-career
```

The merge downloads the base model (about 3.4 GB) and writes the merged weights to `build/`. The conversion clones `llama.cpp` and creates its own virtual environment in `build/`, so the packages of the main environment are not changed.

### Calling the model

Prompts are sent in raw mode, so Ollama adds no template of its own.

```python
import json, urllib.request
from prompt import render

body = {"model": "qwen3-career", "prompt": render("Write a professional summary ..."), "raw": True, "stream": False, "options": {"temperature": 0}}
request = urllib.request.Request("http://localhost:11434/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
print(json.load(urllib.request.urlopen(request))["response"])
```

## 2. Results

Quantization changes the weights slightly, so single words differ from the fp16 answers and later words follow. Identical text is therefore a strict measure. The decisive measure is the share of answers that pass the rule checks of the evaluation. The check ran on the 180 stored test prompts of the resume tasks with the 8 bit model on an Apple M3 with 16 GB.

| Task | Valid, 8 bit | Valid, fp16 | Invented facts, 8 bit | Invented facts, fp16 | Identical answers | Word overlap | Tokens per second |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `resume_generation` | 0.883 | 0.917 | 0.050 | 0.033 | 18 of 60 | 0.969 | 43.8 |
| `resume_improvement` | 0.933 | 0.950 | 0.017 | 0.000 | 17 of 60 | 0.965 | 38.8 |
| `profile_summary` | 0.950 | 0.950 | 0.000 | 0.017 | 6 of 60 | 0.806 | 39.2 |

* In total 166 of 180 answers pass all checks (fp16: 169 of 180).
* 41 of 180 answers are identical to the fp16 answer, and the word overlap is 0.81 to 0.97.
* The differences in the valid share correspond to one or two answers per task, within the margin of a sample of 60.
* Speed is about 40 tokens per second. A resume of about 250 tokens takes roughly 6 seconds.

## 3. Limits

* The check covers the three resume tasks. The six original tasks were not rerun on the 8 bit model.
* The 8 bit model was measured on one machine (Apple M3, 16 GB). Speed differs on other hardware.
* The merged weights and the GGUF file are not tracked in git. They are recreated with the commands above from the adapter, which is stored in the Hugging Face repository named in `../README.md`.
