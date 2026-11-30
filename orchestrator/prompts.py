SYSTEM = "You are a careful career assistant. Use only the information given."

# instruction of each task as in training, and the token limit of its answer
TASKS = {
    "resume_to_profile": ("Extract the job titles, skills and education from this resume. Answer with JSON.\n\nResume:\n", 160),
    "job_to_skills": ("List the key skills this job requires that are written in the text, as a JSON list.\n\n", 300),
    "resume_job_matching": ("Rate how well this resume fits the job. Answer with JSON: fit is one of no_fit, weak_fit, medium_fit or strong_fit.\n\n", 64),
    "resume_improvement": ("Improve this resume. Keep every fact and do not add information.\n\nResume:\n", 700),
    "profile_summary": ("Write a professional summary of 2 to 3 sentences for this profile. Use only the information given.\n\nProfile:\n", 160),
}


def clip(text, limit):
    # cut at a whole word, as in the training data
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0]


def user_message(task, body):
    return TASKS[task][0] + body


def render(user, system=SYSTEM):
    # chat format of Qwen3 with the empty think block, as in training and evaluation
    return f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
