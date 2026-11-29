# Blind review of base and tuned answers

Pairwise comparison of the untuned Qwen3-1.7B and the tuned model on the three resume tasks.

## Method

* 24 pairs: 8 per task, drawn with a fixed seed (2026) from the 60 validation prompts per task of `../predictions/synth_validation.jsonl`.
* For each pair the order of the two answers is random. The assignment to base and tuned is stored in `review_key.json` and was not opened until all verdicts were written.
* The judge is a large language model, not a human. Verdicts and reasons are in `review_verdicts.json`.
* Rule: an answer loses when it invents facts, drops facts or ignores the instruction (for example the first person in a summary). When both are faithful, the clearer answer wins. A tie is allowed.

## Results

| Task | Tuned wins | Base wins | Ties |
| --- | --- | --- | --- |
| `resume_generation` | 8 | 0 | 0 |
| `resume_improvement` | 3 | 3 | 2 |
| `profile_summary` | 6 | 0 | 2 |
| All | 17 | 3 | 4 |

The letter shown first won 8 times and the second letter 12 times, so no strong position effect.

## Observations

* Generated resumes: every base answer adds content that is not in the profile (placeholders, certifications, a second language, a society membership, invented figures or skills). The tuned answers add nothing but stay close to the wording of the input and do not rewrite it.
* Summaries: the base answers state years of experience that the dates do not support, use the first person or add filler. The tuned answers are faithful and plainer.
* Improvement: both models keep nearly all facts. The tuned model gives clearer structure but drops a bullet in 6 of 60 answers, the base in 1 of 60 (rough automatic count). In two reviewed pairs a dropped bullet decided the verdict.
* Data artifact: the repair of capital-letter lines turned `NoSQL` into `no sql` in 54 of 4,342 training targets (30 raw teacher outputs contained `NO SQL`). The tuned model reproduced it in 2 of 60 answers.

## Limits

* One judge, 8 pairs per task.
* The blinding is incomplete. Base and tuned answers differ in style (markdown, placeholders, closing remarks), so the origin of an answer can often be guessed.
* The rule gives most weight to faithfulness, which favours the tuned model by design. Richer wording of the base answers is not rewarded.
* `review_items.md` holds the pairs in blinded form so that the review can be repeated by a human.

## Files

| File | Content |
| --- | --- |
| `review_items.json`, `review_items.md` | The 24 pairs with inputs, blinded |
| `review_key.json` | Assignment of answers to models |
| `review_verdicts.json` | Winner and reason per pair |
