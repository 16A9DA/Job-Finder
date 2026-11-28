# Dataset report

Status: first collection round. Several statements here were corrected by the audit and the rebuild (resume-atlas was dropped, skills gap and category tasks were removed). See `REBUILD_REPORT.md` for the current data.

Date of review: 2026-11-28. Scope: dataset research, collection and preparation for fine-tuning Qwen3-1.7B. No training was run.

## 1. Method

1. Searched the Hugging Face Hub (API search by keyword, sorted by downloads) for resume, job description, matching, career guidance, skill gap and resume generation data. Over 100 distinct candidates appeared.
2. Shortlisted 19. For each, the dataset card was read, the license field checked, and real rows streamed to inspect columns and sample values. The card alone was never trusted.
3. Scanned for emails and phone numbers. First on 100 rows, then on the full files for the approved ones.
4. Approved 6 datasets and rejected 13, each with a written reason in `manifests/datasets.json`.
5. Downloaded the approved ones at a fixed revision and built the chat examples.

The first scan on 100 rows was misleading for one dataset. The structured resumes looked clean in the first rows, but the full scan showed 4,607 email fields. Almost all use example.com, example.org or example.net, so they are synthetic. Lesson: scan the full file.

## 2. Approved datasets

| Dataset | License | Rows | Notes |
| --- | --- | --- | --- |
| datasetmaster/resumes | MIT | 4,817 | Structured JSON resumes. About 95 percent synthetic. |
| ahmedheakl/resume-atlas | MIT | 13,389 | Resume text with a category label. Small words removed. |
| nonameee12233/job-resume-matching | MIT | 9,544 resumes, 1,167 jobs, 122,560 pairs | Real job posts. Match scores come from a formula. |
| lang-uk/recruitment-dataset-job-descriptions-english | MIT | 141,897 | IT jobs from one platform. A sample of 15,000 is used. |
| Pradeep016/career-guidance-qa-dataset | CC BY 4.0 | 1,620 | Short question and answer pairs. Needs attribution. |
| VamshiSurya/Career-Guidance | MIT | 1,785 | AI career focus. Mostly repeated rows. |

## 3. Tasks and how well they are covered

Train examples are after cleaning and splitting.

| Task | Train examples | Source | Suitability |
| --- | --- | --- | --- |
| 1. Resume to structured profile | 3,808 | datasetmaster/resumes | Weak to medium |
| 2. Job description to skills | 12,938 | nonameee job posts, lang-uk | Medium |
| 3. Resume and job matching | 8,603 | nonameee pairs | Medium, with limits |
| 4. Resume improvement | 0 | none found | Gap |
| 5. Career questions and answers | 1,408 | Pradeep016, VamshiSurya | Weak |
| 6. Skills gap | 5,807 | derived from nonameee | Weak |
| 7. Job specific resume generation | 0 | none found | Gap |
| Extra: resume to job category | 9,435 | resume-atlas | Medium |

Validation has 5,190 examples and test has 5,456, about 10 percent each.

## 4. Quality review per task

**Resume to profile.** The dataset has no resume text, only JSON fields. The script writes a resume style text from the fields, then the target is a small JSON with titles, skills and education. The model learns the output format and field mapping, but the task is easy because the answer is inside the input. It will not show that the model can read a real messy PDF. The synthetic share makes this worse. Use real resumes for evaluation.

**Job description to skills.** The nonameee skill lists come from the authors' keyword extraction, not from people, so they can miss skills or add odd ones. lang-uk gives only one main skill per job and covers IT jobs only. Real, normal English text, which is good.

**Resume and job matching.** The score is computed by the authors' formula from meaning similarity, skills, position, category, experience and education. It is not a human judgement. Every pair in the file is positive (weak, medium or strong), so there are no clear mismatches. A model trained on this cannot learn to say a resume does not fit. The label mix is also artificial: strong pairs are 0.6 percent in the file but about 7 percent in the sample, because all strong pairs are kept and the other two labels are sampled.

**Skills gap.** Derived by comparing the candidate skill list with the job skill list using exact text match. Result: 94 percent of required skills are labelled missing and 51 percent of examples have no matched skill. Different wording ("machine learning" and "ml") counts as missing. This label is noisy and considered unreliable. Options: drop it for the first training run, or rebuild it with a better skill match.

**Career questions and answers.** Small. Answers are short and generic, median 205 characters, and the origin of the answers is not documented. VamshiSurya contributes only 121 train examples because most rows were repeats. This will teach tone, not real advice quality.

**Resume to category.** 43 categories, smallest has 37 train examples. The text has small words removed (0 percent of resumes contain "the"), so it does not look like normal English. Fine for classification, bad for generation. 361 resumes with conflicting labels were removed.

## 5. Cleaning results

| Task | Built | Repeats removed | Conflicts removed | Invalid | Kept |
| --- | --- | --- | --- | --- | --- |
| resume_to_profile | 4,817 | 78 | 0 | 0 | 4,739 |
| resume_to_category | 13,389 | 1,143 | 361 | 0 | 11,885 |
| job_to_skills | 16,167 | 0 | 23 | 0 | 16,144 |
| resume_job_matching | 10,774 | 0 | 0 | 0 | 10,774 |
| skills_gap | 7,995 | 656 | 0 | 0 | 7,339 |
| career_qa | 3,405 | 1,613 | 0 | 28 | 1,764 |

Total after cleaning: 52,645 examples. Conflict means the same input appeared with two different answers, so both were dropped.

## 6. Personal data

Emails, links and phone numbers are replaced in all text. Final train file: 0 emails, 263 `[EMAIL]`, 442 `[URL]`, 6,618 `[PHONE]` markers. Most phone matches are placeholder numbers inside resume-atlas such as 555 or 123 4567890. Names are not collected. No dataset with exposed personal data was approved.

One caveat: company names stay in job posts and in the structured resumes. They are not personal data, but they can identify employers.

## 7. Limitations of the splits

The split is by group so the same resume or question never sits in two splits. Last check found 0 leaks. Known remaining overlap:

* The same job post can be in matching test and in job skills train, because jobs are grouped by job id in one task and candidates in the other.
* Near duplicates that are not identical text, for example resumes with small edits, are not detected.
* resume-atlas and the nonameee resumes may come from the same original source. They are matched by text key only when the first 200 letters agree. Since resume-atlas has small words removed, the match likely fails, so overlap between them is possible.

## 8. Gaps

* Resume improvement: no public dataset with rewrite examples and a permissive license.
* Job specific resume generation: only one candidate, with a Llama license and many real emails. Rejected.
* Clear mismatches for matching, human labelled matching, and real resume to profile pairs.

## 9. Suggested next steps

1. Decide about skills gap: drop it or rebuild with synonym aware matching.
2. Create negative matching pairs by pairing resumes with jobs from other categories, and label them as no match. This is derived data, not invented, but needs a clear note in the thesis.
3. Read 100 random examples per task by hand and note error rates.
4. Collect a small real evaluation set of resumes with permission, to test profile extraction.
5. Measure Qwen3-1.7B without fine-tuning on the test split first, so improvement can be shown.
6. For resume improvement and generation, plan to build a small dataset by hand or with a larger model, and report it as synthetic.
