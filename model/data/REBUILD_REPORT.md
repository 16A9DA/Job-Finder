# Rebuild report

Date: 2026-11-28. This report covers the rebuild that followed `AUDIT_REPORT.md`. The audit described the first version of the data. This report describes the new version and checks each audit finding against it. Nothing was trained.

All numbers below come from the audit scripts in `model/evaluation/`, rerun on the final files. The raw results are in `model/data/manifests/audit/`.

## 1. What changed and why

| Audit finding | Decision | Result |
| --- | --- | --- |
| A. Contact data left in resume-atlas (23% of its examples) | Dropped resume-atlas completely. Hardened the scrubber (links in any letter case, bare domains with a path, bare 10 digit numbers). | Emails, links and 10 digit numbers left in the final prompts: 0, 0, 0. |
| B. Test answers visible in other tasks, 96% of test jobs seen in train | Dropped skills gap. Jobs and resumes are now grouped across all tasks, and a resume and job pair is only used when both fall in the same split. | Job texts in more than one split: 0 (was 514). Test jobs found in train: 0 for both tasks (was 96%). |
| C. Near duplicate resumes across splits | Resume and job texts with cosine similarity of 0.9 or higher form one group and share a split. | Matching test resumes with a twin at 0.90 or higher in train: 3 of 687 (was 79 of 603). |
| D. Think block in the chat template | Convention fixed: `enable_thinking=False` for training text and inference prompt, loss on the answer tokens. Checked by `check_template.py`. | 54,024 of 54,024 examples start with the exact inference prompt. Loss covers 19.6 tokens on average. |
| E. Weak labels | Removed skills gap and resume to category. Matching gets derived negatives. Job skill targets keep only skills written in the text. | See section 4. |

New data added: `jjzha/skillspan` (human labelled skills) and the real candidate CVs from `lang-uk`. Round 2 research found nothing for resume improvement or CV generation, so those two tasks still have no data.

ESCO and O*NET were not downloaded. They would only be used to rebuild skills gap, which is dropped for now. The ESCO license is probably CC BY 4.0 through the European Commission legal notice, but I could not confirm it at ESCO level. O*NET is CC BY 4.0, read on the official page.

## 2. Final dataset

| Task | Train | Validation | Test | Source |
| --- | --- | --- | --- | --- |
| job_to_skills | 12,618 | 1,553 | 1,611 | nonameee job posts, lang-uk job posts |
| resume_job_matching | 12,475 | 1,719 | 1,670 | nonameee pairs and derived negatives |
| resume_to_skill_area | 9,571 | 1,228 | 1,199 | lang-uk candidate CVs |
| resume_to_profile | 3,771 | 487 | 481 | datasetmaster resumes |
| skill_extraction | 1,771 | 1,068 | 1,038 | skillspan |
| career_qa | 1,410 | 194 | 160 | Pradeep016, VamshiSurya |
| **All** | **41,616** | **6,249** | **6,159** | |

Total 54,024 examples. Shares are 77.0, 11.6 and 11.4 percent, not exactly 80, 10 and 10. Two reasons: skillspan keeps its official splits, and pairs whose resume and job fall in different splits are dropped (593).

Sources of train examples: nonameee 13,101, lang-uk jobs 11,992, lang-uk candidates 9,571, datasetmaster 3,771, skillspan 1,771, Pradeep016 1,283, VamshiSurya 127.

## 3. Method changes

**Grouping.** Every resume text, job text and question belongs to a group. Near copies are merged with TF-IDF cosine similarity of 0.9 or higher, using a union-find. A group is assigned to one split by a hash. Resume and job texts share this across tasks, so a job used in matching and in job_to_skills lands in the same split for both. Validation and test therefore contain jobs and resumes that training never saw.

**Matching pairs.** A pair is only valid when the candidate and the job are in the same split. I decide the split of each candidate and job first, then choose pairs split by split. Train is capped (4,000 medium, 4,000 weak, all 506 strong, 4,000 negatives). Validation and test use every pair that exists plus 800 negatives each. Answer is now `{"fit": ...}` with labels no_fit, weak_fit, medium_fit and strong_fit. The score was removed because it only repeated the label.

**Negatives.** A negative is a candidate and a job with no skill in common that are not listed as a match. Half come from different categories and half from the same category. This is derived data, not human labelled.

**Job skills.** For the nonameee posts, a target skill is kept only if it is written in the shown text (normalised, case and punctuation ignored). Jobs with fewer than 3 such skills are skipped. Result: 4,821 of 14,588 listed skills (33%) were supported. Audit check: 0 of 3,437 train target skills are missing from their text.

**Skill extraction.** Spans come from skillspan BIO tags (skills and knowledge). Sentences without any span are the majority, so 30% as many are kept to teach the model to answer with empty lists. Sentences under 5 or over 100 words are removed.

**Candidate CVs.** Real CVs from the Djinni platform with two labels written by the candidates: main skill and years of experience. CVs that mention a social handle or profile are excluded.

## 4. Quality of the new data

**Matching labels.**

| Split | no_fit | weak_fit | medium_fit | strong_fit |
| --- | --- | --- | --- | --- |
| train | 3,984 | 3,992 | 3,993 | 506 |
| validation | 710 | 362 | 641 | 6 |
| test | 707 | 361 | 592 | 10 |

The majority class is 32% in train and 41 to 42% in validation and test. Strong_fit has 6 and 10 examples in the evaluation sets, so it cannot be scored on its own. Report it merged with medium_fit, or not at all. Validation and test use only about 104 and 110 distinct jobs, so matching scores have a wide margin of error.

**Shortcut risk in the negatives.** In the built pairs, the share with different candidate and job categories is 4% for strong, 8% for medium, 16.5% for weak and 50% for no_fit. A model can use category as a partial hint. The same category negatives with zero shared skills reduce this, but do not remove it. Weak positives can also have zero shared skills. Always compare against a simple baseline that uses only the category.

**Skill extraction.** 22% of examples have empty answers. Every answer phrase is found in its sentence (0 missing). Median phrase length is 2 words. Test has 1,038 sentences with 1,000 skill and 881 knowledge phrases.

**Candidate CVs.** 41 main skill classes in train. Majority class JavaScript, 16.4% of train, so guessing it scores about 17%. The years label has 15 values with the most common at about 10%. The top value of 11 is probably "10 or more" rather than a real count. The labels are self reported.

**Job skills.** 626 of 12,618 train examples are skill lists from nonameee (median 5 skills). The other 11,992 are title and main skill from lang-uk (majority JavaScript 12.9%). So job_to_skills is mostly the second kind. Score the two kinds separately.

**Other.** Profile extraction is still a copy task: 100% of target skills appear literally in the input, and the source is mostly synthetic. Career Q&A is unchanged (1,410 train, median answer 205 characters).

## 5. Token lengths and format

Final file, Qwen3 tokenizer with the chat template:

| Split | Mean | Median | p95 | Max | Over 1,024 |
| --- | --- | --- | --- | --- | --- |
| train | 410.5 | 368 | 786 | 944 | 0 |
| validation | 380.7 | 307 | 795 | 916 | 0 |
| test | 375.5 | 305 | 789 | 883 | 0 |

Train text is about 17.1 million tokens per epoch. With the non-thinking template, the part the loss would cover (answer and end marker) is 19.6 tokens on average, 4.8% of all tokens. The loss is computed on a small part of the text. 0 format errors in all splits. The resume job matching prompt is the longest (mean 719 tokens) and is nearly always cut at 1,500 characters per side.

## 6. Remaining risks

1. **Names in candidate CVs.** I could not measure personal names (no name detector installed). A manual look found some. This is a limitation to state in the thesis.
2. **Matching labels** still come from the authors' formula, not from people, and strong_fit is almost empty in the evaluation sets.
3. **Near duplicate check is approximate.** It misses paraphrases. Five skillspan sentences differ only by punctuation or case across splits (exact copies are removed, these are not).
4. **Upstream license of nonameee** is unverified (its card asks for a license check). resume-atlas file is dropped but its raw copy is still on disk in `model/data/raw` (untracked, not read by any script).
5. **Text is cut** at 2,000 characters (1,500 per side for matching). Skills mentioned later cannot be predicted. Raising the limit was postponed.
6. **No data yet** for resume improvement or job specific CV generation.

## 7. Not done, and for your decision

* Raising the text limit (proposal 8) and rebalancing the task mix (proposal 9). I postponed them until a baseline run shows whether they matter.
* A small pilot (about 300 examples) for resume improvement and CV generation, following the plan in `AUDIT_REPORT.md` section 10.
* Rebuilding skills gap with ESCO or O*NET.
* A baseline run of the untouched Qwen3-1.7B on the validation set.

## Reproduce

```bash
python model/scripts/download.py
python model/scripts/prepare.py
python model/scripts/split.py
python model/evaluation/check_template.py
```

Audits: `audit_counts.py`, `audit_tokens.py`, `audit_jobs.py`, `audit_dupes.py`, `audit_quality.py`, `audit_licenses.py`, `audit_candidates.py` in `model/evaluation/`.
