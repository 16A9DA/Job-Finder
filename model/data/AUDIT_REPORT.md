# Dataset quality audit

Status: this audit describes the first version of the data. The findings were acted on in the rebuild, see `REBUILD_REPORT.md` for the current numbers.

Date: 2026-11-28. Scope: `model/data/processed/{train,validation,test}.jsonl` (52,645 examples) before any Qwen3-1.7B fine-tuning. Nothing was downloaded except the Qwen3 tokenizer files, nothing was trained, and no existing data or script was changed. All checks are read-only scripts in `model/evaluation/`, their raw numbers are in `model/data/manifests/audit/`.

## 0. Summary

The data is well formed and fits the context window, but it is **not ready for training yet**. Four problems should be fixed or accepted explicitly first.

| # | Finding | Severity | Section |
| --- | --- | --- | --- |
| A | resume-atlas still contains personal contact fragments in 23% of its examples. The regex scrubber could not detect them. | High | 7 |
| B | Test answers for `job_to_skills` are visible inside training `skills_gap` prompts (74 of 108 test examples). Matching and gap test jobs are almost all seen in training. | High | 3 |
| C | About 8% of category test resumes and 13% of matching test resumes have a near-duplicate in train, and for category the twin has the same label 96 times out of 99. | Medium | 4 |
| D | The Qwen3 chat template adds an empty think block to training text, which does not match default inference. | Medium | 5 |
| E | The skills gap labels, the matching labels and the profile task are weak as training signals. | Medium | 7 |

Checks that passed: no format errors in 52,645 examples, no example above 950 tokens, no resume text shared exactly between splits, licenses and revisions unchanged on the Hub.

Two statements in the earlier `REPORT.md` are corrected here. First, "final train file: 0 emails" was true for normal emails only. Second, the job overlap between tasks was described as a small known overlap, but it is large (section 3).

## 1. Examples per task and split

| Task | Train | Validation | Test | Total |
| --- | --- | --- | --- | --- |
| career_qa | 1,408 | 176 | 180 | 1,764 |
| job_to_skills | 12,938 | 1,581 | 1,625 | 16,144 |
| resume_job_matching | 8,603 | 1,075 | 1,096 | 10,774 |
| resume_to_category | 9,435 | 1,165 | 1,285 | 11,885 |
| resume_to_profile | 3,808 | 464 | 467 | 4,739 |
| skills_gap | 5,807 | 729 | 803 | 7,339 |
| **All** | **41,999** | **5,190** | **5,456** | **52,645** |

Split shares are 79.8, 9.9 and 10.4 percent.

## 2. Examples per source dataset

| Source | Train | Validation | Test | Share of train |
| --- | --- | --- | --- | --- |
| lang-uk/recruitment-dataset | 12,020 | 1,463 | 1,517 | 28.6% |
| ahmedheakl/resume-atlas | 9,435 | 1,165 | 1,285 | 22.5% |
| nonameee12233/job-resume-matching | 9,521 | 1,193 | 1,204 | 22.7% |
| derived from nonameee (skills_gap) | 5,807 | 729 | 803 | 13.8% |
| datasetmaster/resumes | 3,808 | 464 | 467 | 9.1% |
| Pradeep016/career-guidance-qa-dataset | 1,287 | 158 | 168 | 3.1% |
| VamshiSurya/Career-Guidance | 121 | 18 | 12 | 0.3% |

The nonameee tables supply matching, skills gap and part of job skills, so 36.5% of train comes from that one repository. The Q&A sources are 3.4% of train, so career counselling will be learned from very little data. Task and source mix are not balanced by design, only by what was available.

## 3. Job IDs across tasks and splits

Job IDs are not stored in the processed files. They were rebuilt as follows: `job_to_skills` rows from nonameee carry the job id in the interim group key, matching rows were matched to the raw job table by their job text, and skills gap rows by their required skill list.

| Task | Examples | Job id found | Ambiguous |
| --- | --- | --- | --- |
| job_to_skills, nonameee part | 1,144 | 1,144 | 0 |
| job_to_skills, lang-uk part | 15,000 | not applicable (Djinni ids, other id space, 0 job texts shared with nonameee) | 0 |
| resume_job_matching | 10,774 | 10,774 | 542 (same job text under several ids, reposts) |
| skills_gap | 7,339 | 7,339 | 0 |

**Same job in several splits inside one task.** `job_to_skills` has 0 of 1,144 job ids in more than one split, as designed. `resume_job_matching` has 508 of 940 job ids in more than one split, and `skills_gap` has 440 of 833. This is expected, because those tasks are grouped by candidate, not by job. It means the model sees the same job descriptions during training that it is tested on.

**Test examples whose job also appears in train.**

| Test task (examples with id) | job in train matching | job in train skills_gap | job in train job_to_skills |
| --- | --- | --- | --- |
| resume_job_matching (1,096) | 1,057 (96.4%) | 1,055 (96.3%) | 841 (76.7%) |
| skills_gap (803) | 778 (96.9%) | 761 (94.8%) | 622 (77.5%) |
| job_to_skills, nonameee (108) | 81 (75.0%) | 74 (68.5%) | 0 |

Validation is similar (for example 1,052 of 1,075 matching examples).

**Direct answer leak.** The skills gap prompt contains the line `Required job skills: ...`, which is the job's skill list. That list is the answer to `job_to_skills` for the same job (the prompt keeps up to 20 skills, the answer up to 15). Checked directly: for the nonameee part of `job_to_skills`, the test answer appears word for word as the start of a training skills gap prompt in **74 of 108** test examples (68.5%), and in 85 of 118 validation examples (72%). A model can score well on that test by memorising.

The lang-uk part (93% of `job_to_skills`) is not affected: 14 of 1,625 test job texts (0.9%) also occur in train `job_to_skills`. Reposts inside one source are rare: 39 repeated texts among 15,000 lang-uk jobs, 24 among 1,144 nonameee jobs.

Overall, 514 of 16,972 unique job texts (3.0%) sit in more than one split by exact text key.

## 4. Resume duplicates and near-duplicates

Method. Exact: the first 400 letters and digits of the text, lowercased. Near: TF-IDF with word 1 and 2 grams and English stop words removed, cosine similarity of each validation and test text against all train texts of the same kind (resumes, jobs, questions), one copy per text. This is a detection method with a threshold, not proof of copying. Resume-atlas has its small words removed, so matches between atlas and the other resume sources are harder to detect than matches inside one source.

**Exact.** 22,112 unique resume texts, 0 appear in more than one split. 1,764 unique questions, 0 in more than one split.

**Near-duplicates of validation and test texts in train** (share of unique texts in that split):

| Text | Eval split, unique texts | at least 0.99 | at least 0.95 | at least 0.90 | at least 0.80 |
| --- | --- | --- | --- | --- | --- |
| Category resumes | test 1,254 | 7 | 49 (3.9%) | 99 (7.9%) | 125 (10.0%) |
| Category resumes | validation 1,143 | 8 | 61 (5.3%) | 86 (7.5%) | 118 (10.3%) |
| Matching resumes | test 603 | 2 | 36 (6.0%) | 79 (13.1%) | 162 (26.9%) |
| Matching resumes | validation 596 | 1 | 24 (4.0%) | 63 (10.6%) | 133 (22.3%) |
| Profile resumes | test 466 | 0 | 3 | 7 (1.5%) | 7 |
| Job texts, job_to_skills | test 1,624 | 8 | 22 (1.4%) | 63 (3.9%) | 105 (6.5%) |
| Questions | test 180 | 2 | 2 | 2 (1.1%) | 14 (7.8%) |

Findings:
* Near-duplicate resumes are found inside one task, never across tasks (no match at 0.8 or higher from another resume task). So atlas resumes and nonameee resumes do not look like copies of each other at this threshold.
* For resume to category, the nearest train twin has the **same label in 96 of 99** test cases at 0.90 or higher. Those test examples measure memorisation, about 7.7% of the test set.
* For matching, the twin has the same answer in only 9 of 79 cases, but the answer also depends on the job.
* Matching job texts are almost all repeated: 393 of 431 unique test job texts (91.2%) have a train copy at 0.99 or higher. Same cause as section 3.
* 49 of the 63 near-duplicate test job texts (at 0.90 or higher) in `job_to_skills` are matched with a job from another task.

The closest pairs are saved in `audit/dupes.json` for reading by hand.

## 5. Chat format

Checked all 52,645 rows: exactly the keys `task`, `source`, `messages`. Three messages in the order system, user, assistant. All content is a non-empty string. The system prompt is identical everywhere. No special token text (`<|im_start|>`, `<|im_end|>`, `<think>`) inside the content. Answers have the right shape for their task (valid JSON with the expected keys, or a short single-line category). **0 format errors in train, validation and test.**

Rendered with the real Qwen3 template (`transformers` 5.17.0):

```text
<|im_start|>system
You are a careful career assistant. Use only the information given.<|im_end|>
<|im_start|>user
Q<|im_end|>
<|im_start|>assistant
<think>

</think>

A<|im_end|>
```

The template inserts an **empty think block before the final assistant answer**. For inference the default prompt ends at `<|im_start|>assistant` with no think block, and with `enable_thinking=False` it ends with the empty think block. So training text matches non-thinking inference only. If the model is later run with default settings, the prompt differs from what it learned. This is not a data fault, but one convention must be chosen and used for training, validation and testing. Related decision: whether the loss covers only the answer tokens (recommended) and whether it includes the think block tokens.

Single turn only, constant system prompt, no tool or multi-turn examples.

## 6. Token lengths (Qwen3 tokenizer, full chat template)

| Task | Train mean | Median | p95 | p99 | Max | Answer side tokens mean |
| --- | --- | --- | --- | --- | --- | --- |
| career_qa | 77.9 | 78 | 90 | 95 | 108 | 41.1 |
| resume_to_profile | 205.8 | 206 | 258 | 270 | 380 | 55.0 |
| skills_gap | 245.1 | 243 | 320 | 351 | 402 | 75.5 |
| resume_to_category | 346.2 | 344 | 424 | 477 | 650 | 8.1 |
| job_to_skills | 370.2 | 383 | 640 | 693 | 758 | 27.1 |
| resume_job_matching | 735.1 | 751 | 833 | 871 | 950 | 21.9 |
| **All train** | **397.6** | 345 | 788 | 834 | 950 | 31.4 |

Validation and test are within a few tokens of train for every task (largest example: validation 885, test 925). No example exceeds 1,024 tokens, so a maximum sequence length of 1,024 loses nothing. The earlier character-based estimate (max about 830) was about 14% too low.

Train text is about 16.7 million tokens per epoch. Answer side tokens are 31.4 on average, which includes about 6 tokens of think block, end token and newline, so the loss covers only about 8% of the tokens. For matching the answer is 22 tokens against about 735 prompt tokens.

## 7. Class imbalance and low quality examples

**Category (43 classes).** Train: largest 300 (Education), smallest 37 (Blockchain), ratio 8.1. Majority class is only 3.2% of train and 4.1% of test, so majority guessing scores about 4%. Validation has classes with 1 example and test with 4, so per-class scores are noisy. The labels are a mix of job titles and fields (Java Developer, DotNet Developer, Management, Operations Manager, PMO) so the classes overlap in meaning.

**Matching.** Train labels: weak 3,990 (46.4%), medium 3,981 (46.3%), strong 632 (7.3%), ratio 6.3. Majority baseline on test is 46.7%. **All labels are positive.** The score ranges are 0.43 to 0.58 (weak), 0.58 to 0.68 (medium), 0.68 to 0.76 (strong), so the label is a threshold of the score, and the score adds no new information. The model cannot learn to say a resume does not fit.

**Djinni job to main skill.** 41 skills in train, largest JavaScript 12.9% (1,553), smallest 13. Test has skills with 1 example. Some answers repeat many times: the answer for title "DevOps Engineer" with skill "DevOps" occurs 119 times, "Project Manager" 92 times.

**Skills gap.** 94.3% of all required skills are labelled missing. 50.8% of examples have no matched skill, and 0% have everything matched. Always answering "all missing" gets 94.3% of the skills right. The labels come from exact text comparison, so "machine learning" versus "ml" counts as a gap. This task is considered unreliable as built.

**Profile.** The answer is copied from the input by construction: 100% of target skills appear literally in the input text. Only 0.1% have no education and 0.1% have a company of "Fresher" or "Unknown". This is an easy copying task and it comes from a mostly synthetic source, so it will not show real parsing ability.

**Job to skills, nonameee part.** Only 35.9% of target skills appear literally in the description, so targets were partly normalised or inferred by the dataset authors. Expect low exact-match scores.

**Truncation.** Resume and job text was cut at 2,000 characters (1,500 for each part of a matching prompt). Prompts of 1,990 characters or more, meaning the text reached the limit: category 9,188 of 11,885 (77%), job_to_skills 6,381 of 16,144 (40%), matching 10,604 of 10,774 (98%). Later sections such as education and skills are often cut off, and job skills that appear after the cut cannot be predicted from the text.

**Other flags (all splits).** 1,135 job or resume texts are mostly uppercase (nonameee job posts). 32 contain HTML leftovers, 32 have more than 10% non-ASCII letters, 3 have five or more placeholders, 3 are under 150 characters, 2 contain escaped newline text. These are small.

**Personal data left after scrubbing.** This is the most important quality finding.
* Uppercase links (`HTTPS://...`) were not removed because the link pattern was lowercase only: 392 left, nearly all job board links in job posts.
* **resume-atlas:** the dataset removed `@` and `.` characters, so emails look like `jamesmarcusgmailcom`, and phones are bare 10-digit numbers. The scrubber missed both. **2,759 of 11,885 atlas examples (23.2%)** contain at least one: 1,606 with an email fragment, 1,793 with a 10-digit number. There are 1,002 distinct email fragments and 689 distinct numbers, of which only about 90 look like placeholders (`0123456789`, `5555555555`). Names appear at the start of many resumes as well and were never audited. Some of this may be fake data, but this cannot be determined, so it is treated as personal data.

## 8. Licenses on the original Hugging Face repositories

Read live from the Hub on 2026-11-28 and compared with the manifest.

| Dataset | License on Hub | Same as manifest | Gated | Revision changed since download |
| --- | --- | --- | --- | --- |
| datasetmaster/resumes | MIT | yes | no | no |
| ahmedheakl/resume-atlas | MIT | yes | no | no |
| nonameee12233/job-resume-matching | MIT | yes | no | no |
| lang-uk/recruitment-dataset-job-descriptions-english | MIT | yes | no | no |
| Pradeep016/career-guidance-qa-dataset | CC BY 4.0 | yes | no | no |
| VamshiSurya/Career-Guidance | MIT | yes | no | no |

The declared licenses are consistent. Provenance is a separate question, and the cards leave open points. This table is a technical check, not legal advice.

* **datasetmaster/resumes.** The card says it merges real resumes collected from "various CV submissions" with synthetic ones made with Faker. It does not say whether the real authors consented.
* **ahmedheakl/resume-atlas.** The card documents no source or collection method. The MIT label has no stated origin, and the text looks like a processed copy of a public resume collection. Highest provenance risk, together with finding A.
* **nonameee12233/job-resume-matching.** The card asks authors to "update the license before publishing" and to use a license that matches the data source permissions. So MIT here is not confirmed against the original sources (job postings and an upstream resume dataset). It also asks users to cite the repository.
* **lang-uk Djinni.** MIT on the card, anonymized CVs and job postings from the Djinni platform, with a paper to cite. Posting text is owned by the posters, so the thesis should name the source.
* **Pradeep016.** CC BY 4.0, citation requested. Origin of answers not documented.
* **VamshiSurya.** The card states that responses are AI-generated. The generating model and its terms are not named.

Action for the thesis: cite every source, state the declared licenses, and state clearly that upstream provenance of resume-atlas and nonameee is unverified.

## 9. Proposed changes to existing scripts (not applied)

No script or data was changed by this audit. The proposals below are pending approval.

| # | Change | Fixes |
| --- | --- | --- |
| 1 | In `common.scrub`: case-insensitive link pattern, bare 10-digit numbers to `[PHONE]`, email fragments like `...gmailcom` to `[EMAIL]`. Add name removal for resume-atlas (drop the first line or mask names). If this cannot be done reliably, exclude resume-atlas from training. | A |
| 2 | Group `job_to_skills`, `skills_gap` and `resume_job_matching` by job as well as by candidate. Practical rule: choose 10% of jobs and 10% of candidates for test and 10% each for validation, keep a pair only when candidate and job are in the same split, and drop the cross pairs. | B |
| 3 | Remove the `Required job skills` line from the skills gap prompt for jobs whose skills are asked in `job_to_skills`, or drop the nonameee part of `job_to_skills`. Rule 2 already prevents the leak. | B |
| 4 | Before splitting, link near-duplicate resumes (cosine 0.9 or higher) into one group with union-find, so twins share a split. Also write a `test_clean.jsonl` with the leaked and near-duplicate examples removed, to report next to the full test score. | C |
| 5 | Pick one template convention. Proposed: non-thinking (`enable_thinking=False`) for training, validation and testing, with loss on the answer tokens only. Add a small test that renders a training example and an inference prompt and checks the prefix is identical. | D |
| 6 | Drop `skills_gap` from the first training run, or rebuild it with normalised skills (lowercase, singular, an alias list). | E |
| 7 | For matching, remove the redundant score from the answer. Create negative pairs (resume and job from different categories with low skill overlap), labelled as derived, so the model can answer "does not fit". | E |
| 8 | Raise the clip limit (about 4,000 characters, about 1,000 tokens for resumes), or truncate sections intelligently (keep education and skills). Sequence length 2,048 on a T4 with a 4-bit adapter and batch size 1 is likely possible, but this was not tested. | truncation |
| 9 | Balance the mix: cap answers that repeat more than about 20 times, upsample or weight Q&A and profile, and report results per task rather than only overall. | imbalance |

## 10. Proposal: a high-quality dataset for resume improvement and job-specific CV generation

No suitable public dataset exists (checked in the first report), so a small, carefully built dataset is proposed, labelled as synthetic, with its quality verified rather than assumed.

**Principles.** No invented facts (every employer, title, date, degree, skill and number in an output must come from the input profile). Every example records its origin. Every rule that filters data is written down and counted. Humans check a sample.

**Approved raw material.** About 4,800 structured resumes with no personal contact data (mostly synthetic), 1,167 real job posts, 142,000 IT job posts, and strong and medium match pairs to link profiles to jobs.

### Dataset A: resume improvement

Task: weak resume bullet or summary in, improved version out, same facts.

1. Take responsibilities and summaries from the structured resumes as the fact source.
2. Make weak versions by controlled degradation of good bullets: remove numbers, replace strong verbs with "responsible for" or "worked on", make them passive or vague, merge sentences. Also keep naturally weak bullets (no action verb, no result) found by simple rules.
3. Targets. Option one is the original strong bullet, which is true by construction. Option two is a rewrite by an open-weights teacher model under a strict "facts only" prompt, used to add natural variety. Record the teacher model, version, prompt and seed in each example.
4. Automatic gates, each counted: all numbers, names, dates and tools in the input must be kept, no new number or entity may appear, length between 0.6 and 1.6 times the input, starts with a verb, no first person, no placeholders, no personal data.
5. Human review of 300 randomly chosen examples with a four point rubric (faithful, clearer, concise, not inflated). Stop and rework if more than 5% fail faithfulness.
6. Size target: 5,000 to 8,000 pairs, split by resume (person), never by bullet.

### Dataset B: job-specific CV generation

Task: structured profile plus job description in, tailored resume out.

1. Pair a profile with a job using the existing strong and medium matches, or by category and skill overlap above a threshold. Split so that no person and no job in test appears in train.
2. Targets come from a teacher model, three candidates per pair, with rejection sampling. Gates: every company, title, date, degree and skill in the output exists in the profile (alias list allowed), the skills section is a subset of the profile skills, the share of job skills mentioned does not exceed what the profile supports (no keyword stuffing), valid section format, no personal data. If no candidate passes, the pair is dropped.
3. Optional later step: keep the rejected candidates as "rejected" for preference training, since they show exactly the failure to avoid (invented facts, stuffing).
4. Size target: 3,000 to 5,000 pairs.

### Evaluation set (shared)

A human-written test set of 100 to 200 examples, written by the author or by volunteers with a signed consent and, if real resumes are used, approval from the university ethics process. Metrics: rate of facts not in the profile (main metric, should be 0), job skill coverage within the supported limit, human rubric on 100 samples, and an LLM judge only as a second opinion. Compare the base Qwen3-1.7B, the fine-tuned model and the teacher.

### Risks and mitigations

| Risk | Handling |
| --- | --- |
| Synthetic data teaches the teacher's style, not real recruiter taste | Human sample, human-written test set, state it clearly in the thesis |
| Teacher model licence limits training use | Use an open-weights model with a permissive licence, record it, avoid services whose terms forbid training on outputs |
| Model learns to invent facts | Strict gates, faithfulness as the main metric, rejected examples kept |
| Source resumes are mostly synthetic | Say so, test on a small set of real, consented resumes |
| Work effort | Estimated about two weeks for a first version of 3,000 examples in each task |

## 11. Limits of this audit

* Personal data checks are regular expressions. They do not detect names, addresses or other free text identifiers.
* Near-duplicate detection uses TF-IDF with a threshold. It can miss paraphrases and the match between resume-atlas (small words removed) and other resumes is weaker.
* Token counts use the Qwen3 tokenizer and chat template from `transformers` 5.17.0. A different library version may render slightly different template tokens.
* The license check reads repository metadata and cards. It is not a legal review, and it cannot confirm the rights of the original authors.
* Job id recovery is exact for nonameee tasks, but 542 matching examples have a job text shared by several ids (reposts), so those counts are approximate.

## Reproduce

```bash
python model/evaluation/audit_counts.py
python model/evaluation/audit_tokens.py
python model/evaluation/audit_jobs.py
python model/evaluation/audit_dupes.py
python model/evaluation/audit_quality.py
python model/evaluation/audit_licenses.py
```

Each script writes one JSON file to `model/data/manifests/audit/`.
