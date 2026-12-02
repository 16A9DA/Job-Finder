# Serving

Runs the fine-tuned model on a local machine through Ollama. The adapter of `../training/result/full/adapter/` is merged into Qwen3-1.7B, converted to a quantized GGUF file (8 bit) and registered as the Ollama model `qwen3-career`.

## Contents

| File | Purpose |
| --- | --- |
| `prompt.py` | Builds the chat prompt in the format of training and evaluation. A test compares it with every stored evaluation prompt. |
| `merge_adapter.py` | Merges the adapter into the base model. Checks the SHA-256 fingerprint of the adapter first. |
| `build_gguf.sh` | Converts the merged model with `llama.cpp` in a separate virtual environment (`build/venv`), because the converter needs transformers 4, and creates the Ollama model with the `Modelfile`. The tokenizer files are taken from the base model. |
| `Modelfile` | Ollama definition. The template passes the prompt unchanged, so the format is the one built by `prompt.py`. Greedy decoding. |
| `resume_checks.py` | Rule checks for generated resumes and summaries: length, layout, first person, filler, capital-letter lines and facts that are not in the input. They are the checks of the final test and reproduce its stored resume scores. |
| `check_ollama.py` | Answers the 180 stored test prompts of the resume tasks through Ollama and scores the answers with the rule checks of `resume_checks.py`. Reports, per task, the valid share and the invented facts next to the evaluated fp16 model, plus identical answers, word overlap and speed. The answers are saved to `build/ollama_answers.jsonl`. |

## Creation of the local model

```bash
pip install torch transformers peft
python model/serving/merge_adapter.py
bash model/serving/build_gguf.sh
ollama run qwen3-career
```

The model is created with the commands above. The merge downloads the base model (about 3.4 GB) and writes the merged weights to `build/`. The conversion clones `llama.cpp` and creates a virtual environment in `build/`, so the packages of the main environment are not changed. Both folders are ignored by git. The GGUF file is about 1.8 GB.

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

Quantization changes the weights slightly, so single words differ from the fp16 answers and later words follow. Identical text is therefore a strict measure. The decisive measure is the share of answers that pass the rule checks of the evaluation. The result of the run on the 180 stored test prompts of the resume tasks, with the 8 bit model (`qwen3-career`) on an Apple M3 with 16 GB:

| Task | Valid, 8 bit | Valid, fp16 | Invented facts, 8 bit | Invented facts, fp16 | Identical answers | Word overlap | Tokens per second |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `resume_generation` | 0.883 | 0.917 | 0.050 | 0.033 | 18 of 60 | 0.969 | 43.8 |
| `resume_improvement` | 0.933 | 0.950 | 0.017 | 0.000 | 17 of 60 | 0.965 | 38.8 |
| `profile_summary` | 0.950 | 0.950 | 0.000 | 0.017 | 6 of 60 | 0.806 | 39.2 |

In total 166 of 180 answers pass all checks (fp16: 169 of 180) and 41 are identical to the fp16 answer. The differences in the valid share correspond to one or two answers per task, which is within the margin of a sample of 60. The 8 bit model is therefore used as it is. A resume of about 250 tokens takes roughly 6 seconds.
