# Model data

Training data for fine-tuning Qwen3-1.7B on career tasks. Nothing here starts training. This folder only collects, cleans and splits public data.

## Folders

| Folder | Content | In git |
| --- | --- | --- |
| `raw/` | Files exactly as downloaded from Hugging Face | No |
| `interim/` | Cleaned examples, one file per task | No |
| `processed/` | Final `train.jsonl`, `validation.jsonl`, `test.jsonl` | No |
| `manifests/` | Dataset list, download log, counts | Yes |

Raw, interim and processed files are rebuilt by the scripts, so they stay out of git. Model weights are ignored too.

## Run order

Run from the repo root.

```bash
pip install huggingface_hub pandas pyarrow
python model/scripts/download.py
python model/scripts/inspect_raw.py
python model/scripts/prepare.py
python model/scripts/split.py
```

| Script | What it does |
| --- | --- |
| `download.py` | Downloads the approved datasets at a fixed Hub revision. Saves size and sha256 in `manifests/download_log.json`. |
| `inspect_raw.py` | Counts rows, empty cells, emails, links and phones. Saves `manifests/raw_profile.json`. |
| `prepare.py` | Scrubs contact details, builds chat examples per task, removes invalid rows, repeats and conflicting answers. Saves `manifests/prepare_stats.json`. |
| `split.py` | Splits 80, 10, 10 by group, checks for leakage, writes the final files. Saves `manifests/processed_stats.json`. |
| `common.py` | Shared helpers. |

## Datasets used

Full details, row counts and reasons for rejected datasets are in `manifests/datasets.json`.

| Dataset | License | Used for |
| --- | --- | --- |
| datasetmaster/resumes | MIT | Resume to profile |
| ahmedheakl/resume-atlas | MIT | Resume to job category |
| nonameee12233/job-resume-matching | MIT | Job to skills, resume and job matching, skills gap |
| lang-uk/recruitment-dataset-job-descriptions-english | MIT | Job to skills |
| Pradeep016/career-guidance-qa-dataset | CC BY 4.0 | Career questions and answers |
| VamshiSurya/Career-Guidance | MIT | Career questions and answers |

Pradeep016/career-guidance-qa-dataset needs attribution under CC BY 4.0. Keep this table in any publication of the model.

## Example format

Each line of the final files is one chat example. The tokenizer for Qwen3 turns `messages` into its chat template at training time.

```json
{
  "task": "resume_to_category",
  "source": "ahmedheakl/resume-atlas",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}
```

## Result

| Split | Examples |
| --- | --- |
| train | 41,999 |
| validation | 5,190 |
| test | 5,456 |

Longest example is about 830 tokens, so a sequence length of 1024 fits.

## Splits and leakage

The split uses a hash of a group key, not random numbers, so it repeats exactly. The group is the resume text, the job id or the question, depending on the task. The same resume found in two datasets gets the same key and stays in one split. `split.py` stops with an error if a group or a user text appears in two splits. Last run: 0 found.

One known overlap: the same job post can appear in the test split of matching and in the train split of job skills, because jobs are grouped by job id there and matching is grouped by candidate. See `REPORT.md`.

## Personal data

Emails, links and phone numbers are replaced with `[EMAIL]`, `[URL]` and `[PHONE]`. A check on the final train file finds 0 emails. The structured resume set has about 95 percent synthetic records, and its name, email and phone fields are never read.

## Gaps

No suitable public dataset was found for resume improvement or for job specific resume generation. See `REPORT.md`.
