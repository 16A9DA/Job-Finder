# Orchestrator

Workflow around the fine-tuned model. The model is the only language model in the pipeline. Tools, rule checks and human approval are handled outside of it.

## Contents

| File | Purpose |
| --- | --- |
| `guardrails.py` | Rule checks for text produced by the model: length, layout, first person, filler phrases, capital-letter lines and facts that are not in the input (numbers, names, acronyms and tool names). The checks are the ones of the final test and reproduce its stored resume scores exactly. |

## Principles

* The model proposes, code executes. API calls and sending are done by code only.
* Generated text is checked before it is shown, and checked again after any edit.
* Job texts from outside are treated as untrusted data and are never part of the instructions of a prompt.
* Nothing is sent without an explicit approval.

## Status

Only the rule checks are implemented. They are used by `../model/serving/check_ollama.py` and tested in `../model/tests/test_guardrails.py`. The workflow graph, the state, the checkpointer and the approval steps are in development.
