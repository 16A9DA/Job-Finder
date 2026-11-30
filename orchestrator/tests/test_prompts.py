import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "model" / "serving"))
import prompt as serving_prompt
from orchestrator.prompts import SYSTEM, TASKS, render, user_message


def test_render_equals_the_serving_prompt():
    assert SYSTEM == serving_prompt.SYSTEM
    assert render("A question") == serving_prompt.render("A question")


def stored_user_messages():
    for line in open(ROOT / "model/evaluation/result/test/predictions/tuned_test.jsonl"):
        r = json.loads(line)
        yield r["task"], r["prompt"].split("<|im_start|>user\n", 1)[1].rsplit("<|im_end|>\n<|im_start|>assistant", 1)[0]
    for line in open(ROOT / "model/evaluation/result/test/predictions/resume_test.jsonl"):
        r = json.loads(line)
        yield r["task"], r["user"]


def test_task_instructions_are_the_ones_of_training_and_evaluation():
    seen = set()
    for task, user in stored_user_messages():
        if task in TASKS and user.startswith(TASKS[task][0]):
            seen.add(task)
    assert {"resume_to_profile", "resume_job_matching", "resume_improvement", "profile_summary"} <= seen


def test_job_to_skills_instruction_is_used_by_the_skill_list_variant():
    users = [u for t, u in stored_user_messages() if t == "job_to_skills"]
    assert any(u.startswith(TASKS["job_to_skills"][0]) for u in users)


def test_user_message_joins_instruction_and_body():
    assert user_message("resume_improvement", "text") == TASKS["resume_improvement"][0] + "text"
