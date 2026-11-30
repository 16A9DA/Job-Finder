# Model data

Training data for fine-tuning Qwen3-1.7B on career tasks. The folder collects, cleans, groups and splits public data, and holds the synthetic resume data.

Related documents: `REBUILD_REPORT.md` describes the current data, `AUDIT_REPORT.md` the audit that led to it and `REPORT.md` the first collection round.

## Folders

| Folder | Content | In git |
| --- | --- | --- |
| `raw/` | Files exactly as downloaded from Hugging Face | No |
| `interim/` | Cleaned examples, one file per task, plus `pools.json` | No |
| `processed/` | Final `train.jsonl`, `validation.jsonl`, `test.jsonl` | No |
| `manifests/` | Dataset lists, download log, counts, audit results | Yes |

Raw, interim and processed files are rebuilt by the scripts, so they stay out of git. Model weights are ignored too.

## Run order

The scripts are run from the repository root.

```bash
pip install huggingface_hub pandas pyarrow scikit-learn transformers
python model/scripts/download.py
python model/scripts/prepare.py
python model/scripts/split.py
python model/evaluation/check_template.py
```

| Script | What it does |
| --- | --- |
| `scripts/download.py` | Downloads the approved datasets at a fixed Hub revision. Saves size and sha256 in `manifests/download_log.json`. |
| `scripts/inspect_raw.py` | Counts rows, empty cells and contact data in the raw files. |
| `scripts/prepare.py` | Scrubs contact details, builds chat examples per task, removes invalid rows, repeats and conflicting answers. |
| `scripts/split.py` | Groups related texts, splits 80, 10, 10 by group, checks for leakage, writes the final files. |
| `scripts/common.py` | Scrubber, text keys, hash split and near duplicate grouping. |
| `evaluation/audit_*.py` | Read only checks. Results go to `manifests/audit/`. |
| `evaluation/check_template.py` | Checks that training text starts with the exact inference prompt. |

## Datasets used

Details, row counts and the reasons for every rejected dataset are in `manifests/datasets.json` and `manifests/datasets_round2.json`.

| Dataset | License | Used for |
| --- | --- | --- |
| datasetmaster/resumes | MIT | Resume to profile |
| nonameee12233/job-resume-matching | MIT | Job to skills, resume and job matching |
| lang-uk/recruitment-dataset-job-descriptions-english | MIT | Job to skills (title and main skill) |
| lang-uk/recruitment-dataset-candidate-profiles-english | MIT | Resume to skill area |
| jjzha/skillspan | CC BY 4.0 | Skill extraction |
| Pradeep016/career-guidance-qa-dataset | CC BY 4.0 | Career questions and answers |
| VamshiSurya/Career-Guidance | MIT | Career questions and answers |

Source note: about 95 percent of the profiles in `datasetmaster/resumes` are templated. Their 38,249 duty sentences contain only 522 distinct values, the company names look generated, and most project descriptions are random words. About 200 profiles look like real resumes. The `resume_to_profile` task and the synthetic resume data therefore teach format and extraction, not realistic careers.

ahmedheakl/resume-atlas was dropped after the audit (contact data left in its text). CC BY 4.0 sources require attribution in any publication of the model. SkillSpan is cited as Zhang et al., NAACL 2022.

## Tasks and size

| Task | Train | Validation | Test |
| --- | --- | --- | --- |
| job_to_skills | 12,618 | 1,553 | 1,611 |
| resume_job_matching | 12,475 | 1,719 | 1,670 |
| resume_to_skill_area | 9,571 | 1,228 | 1,199 |
| resume_to_profile | 3,771 | 487 | 481 |
| skill_extraction | 1,771 | 1,068 | 1,038 |
| career_qa | 1,410 | 194 | 160 |
| **All** | **41,616** | **6,249** | **6,159** |

The longest example of the six original tasks is 944 tokens with the Qwen3 chat template, and 1,064 tokens with the synthetic examples.

No public data exists for resume improvement and job specific CV generation. Resume improvement, resume generation and profile summary are covered by the synthetic data below. Job specific CV generation has no data.

## Example format

Each line of the final files is one chat example.

```json
{
  "task": "resume_job_matching",
  "source": "nonameee12233/job-resume-matching",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "{\"fit\": \"medium_fit\"}"}
  ]
}
```

Convention for training and inference: render with the Qwen3 chat template and `enable_thinking=False`, and compute the loss on the answer tokens only. `check_template.py` confirms that every training text starts with the exact inference prompt.

## Splits and leakage

Every resume text, job text and question belongs to a group. Texts that are near copies (cosine similarity 0.9 or higher) are merged into one group. A hash of the group decides its split, so the split repeats exactly and no random numbers are used. Resume and job groups are shared across tasks, so a job used in two tasks stays in one split.

A resume and job pair is only used when both sides are in the same split. Skill extraction keeps the official SkillSpan train, dev and test splits.

`split.py` stops with an error if a resume group, job group, question or input text appears in two splits. Last run: 0 found.

## Personal data

Emails, links and phone numbers are replaced with `[EMAIL]`, `[URL]` and `[PHONE]`. In the final files the audit finds 0 emails, 0 links and 0 bare 10 digit numbers. CVs that mention a social handle are excluded. Personal names cannot be detected with these tools, so some names may remain in the candidate CVs.

## Known limits

Short version, see `REBUILD_REPORT.md` for numbers.

* Matching labels come from the authors' formula. No-fit pairs are derived, not human labelled. Evaluation uses only about 110 distinct jobs and 6 to 10 strong_fit examples.
* Profile extraction is a copy task from a mostly synthetic source.
* Text is cut at 2,000 characters (1,500 per side in matching).
* Career question answering is small.

## Synthetic resume data

`synthetic/` holds the output of `model/training/generate_resume_data.ipynb`. It is tracked in git because the teacher run on a GPU cannot be repeated exactly.

| File | Content |
| --- | --- |
| `synthetic_raw.jsonl` | Unfiltered teacher outputs, 2,000 profiles for resume generation and summary |
| `synthetic_rejected.jsonl` | Outputs that failed a check, with the reasons and the words that were not in the source |
| `synthetic_v2.jsonl` | Examples that passed the checks, in chat format with the split of the source profile |
| `synthetic_stats.json` | Counts and rejection reasons |

Kept examples: 1,420 resume generation, 1,420 resume improvement and 1,502 profile summary. 333 of the 2,000 profiles were left out because their summary is random words. Only train and validation profiles were used, the test split is untouched.
