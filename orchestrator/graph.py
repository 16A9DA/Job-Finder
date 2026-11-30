import json
import math
import re
from collections import Counter

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .guardrails import BLOCKING, check_send, check_text, dropped_units, sanitize_job_text
from .layout import compose, parse_cv
from .prompts import clip, user_message
from .state import State

REQUEST = re.compile(r"(?:as|for)\s+(?:an?\s+)?(?P<role>.+?)(?:\s+(?:role|position|job|vacancy))?(?:\s+in\s+(?P<loc>.+?))?[.?!]*$", re.I)
ALIASES = {"js": "javascript", "ts": "typescript", "k8s": "kubernetes", "nodejs": "node.js", "node": "node.js", "golang": "go", "postgres": "postgresql", "ci cd": "ci/cd"}
FIT_RANK = {"strong_fit": 3, "medium_fit": 2, "weak_fit": 1, "no_fit": 0}
# word range of a resume that may be approved, wider than in the evaluation because real CVs are longer
RESUME_WORDS = (60, 800)


def norm(skill):
    skill = re.sub(r"\s+", " ", str(skill).strip().lower())
    return ALIASES.get(skill, skill)


def parse_json(text):
    # the model answers with JSON, a few words around it are tolerated
    for start, end in (("{", "}"), ("[", "]")):
        a, b = text.find(start), text.rfind(end)
        if a != -1 and b > a:
            try:
                return json.loads(text[a : b + 1])
            except ValueError:
                pass
    return None


def strings(value):
    return [str(x) for x in value if isinstance(x, (str, int, float))] if isinstance(value, list) else []


def build_graph(model, jobs, mailer, checkpointer=None, allowed=(), max_jobs=6):
    def parse_request(state):
        if state.get("role"):
            return {}
        match = REQUEST.search(state.get("request", "").strip())
        return {"role": (match.group("role") if match else "").strip(), "location": (match.group("loc") or "").strip() if match else ""}

    def confirm_request(state):
        answer = interrupt({"type": "confirm_request", "role": state.get("role", ""), "location": state.get("location", "")})
        answer = answer if isinstance(answer, dict) else {}
        return {"role": answer.get("role") or state.get("role", ""), "location": answer.get("location", state.get("location", ""))}

    def read_cv(state):
        data = parse_json(model.generate("resume_to_profile", clip(state["cv_text"], 2000)))
        data = data if isinstance(data, dict) else {}
        profile = {key: strings(data.get(key)) for key in ("job_titles", "skills", "education")}
        return {"profile": profile, "log": [] if data else ["profile_not_parsed"]}

    def fetch_jobs(state):
        found, log = [], []
        for job in jobs.search(state["role"], state.get("location", ""))[:max_jobs]:
            text, flags = sanitize_job_text(job["text"])
            log += [f"injection_removed {job['id']}: {f}" for f in flags]
            found.append({**job, "text": text})
        return {"jobs": found, "status": "" if found else "no_jobs", "log": log}

    def analyze_gap(state):
        cv = state["cv_text"]
        counts, ranked = Counter(), []
        known = {norm(s) for s in state["profile"]["skills"]}
        lower = cv.lower()
        for job in state["jobs"]:
            body = f"Job title: {job['title']}\nJob description:\n{clip(job['text'], 2000)}"
            job_skills = {norm(s) for s in strings(parse_json(model.generate("job_to_skills", body)))}
            counts.update(job_skills)
            fit = parse_json(model.generate("resume_job_matching", f"Resume:\n{clip(cv, 1500)}\n\nJob: {job['title']}\n{clip(job['text'], 1500)}"))
            fit = fit.get("fit") if isinstance(fit, dict) else None
            overlap = sum(1 for s in job_skills if s in known or s in lower)
            ranked.append({"id": job["id"], "title": job["title"], "company": job["company"], "location": job["location"], "url": job["url"], "fit": fit, "skills_in_cv": overlap})
        # the fit label of the model first, then the number of required skills that the CV already shows
        ranked.sort(key=lambda j: (-FIT_RANK.get(j["fit"], -1), -j["skills_in_cv"], j["id"]))
        n = len(state["jobs"])
        threshold = 1 if n < 3 else max(2, math.ceil(0.3 * n))
        # most frequent first, ties in alphabetical order, so that the result does not depend on set ordering
        requirements = [s for s, c in sorted(counts.items(), key=lambda item: (-item[1], item[0])) if c >= threshold]
        have = [s for s in requirements if s in known or s in lower]
        return {"matches": ranked, "requirements": requirements, "have": have, "missing": [s for s in requirements if s not in have]}

    def confirm_skills(state):
        answer = interrupt({"type": "confirm_skills", "role": state["role"], "location": state.get("location", ""), "jobs": state["matches"],
                            "requirements": state["requirements"], "have": state["have"], "missing": state["missing"]})
        answer = answer if isinstance(answer, dict) else {}
        confirmed = [norm(s) for s in strings(answer.get("confirmed")) if norm(s) in state["missing"]]
        ids = {j["id"] for j in state["matches"]}
        target = answer.get("target") if answer.get("target") in ids else state["matches"][0]["id"]
        return {"confirmed": confirmed, "target": target}

    def build_resume(state):
        # the model improves CVs in the plain layout it was trained on, so the CV is put into that layout first
        cv, found = parse_cv(state["cv_text"])
        have = {s.lower() for s in cv["skills"]}
        cv["skills"] += [s for s in state.get("confirmed", []) if s.lower() not in have]
        plain = compose(cv) if found else state["cv_text"].strip()
        body = clip(plain, 2000)
        log = (["layout_not_found"] if not found else []) + (["cv_clipped"] if len(body) < len(plain) else [])
        return {"draft": model.generate("resume_improvement", body), "improve_input": user_message("resume_improvement", body), "log": log}

    def check_resume(state):
        issues = check_text("resume_improvement", state["draft"], state["improve_input"], False, words=RESUME_WORDS)
        # content of the CV that is missing in the draft is a warning, the person decides whether it matters
        dropped = dropped_units(state["improve_input"].split("Resume:\n", 1)[1], state["draft"])
        return {"issues": issues + (["dropped_content"] if dropped else []), "dropped": dropped}

    def review_resume(state):
        blocking = [i for i in state["issues"] if i in BLOCKING]
        answer = interrupt({"type": "review_resume", "draft": state["draft"], "issues": state["issues"], "blocking": blocking, "dropped": state.get("dropped", [])})
        answer = answer if isinstance(answer, dict) else {}
        action = answer.get("action", "reject")
        if action == "edit" and answer.get("text"):
            return {"decision": "edit", "draft": answer["text"]}
        if action == "approve":
            return {"decision": "blocked" if blocking else "approve", "log": ["approval_blocked"] if blocking else []}
        return {"decision": "reject", "status": "rejected"}

    def prepare_application(state):
        job = next((j for j in state["jobs"] if j["id"] == state.get("target")), state["jobs"][0])
        body = f"Dear hiring team,\n\nI would like to apply for the position {job['title']} at {job['company']}. My resume is below.\n\n{state['draft']}\n"
        return {"package": {"job_id": job["id"], "job": job["title"], "company": job["company"], "url": job["url"],
                            "recipient": job.get("apply_email"), "subject": f"Application: {job['title']}", "body": body}}

    def approve_send(state):
        answer = interrupt({"type": "approve_send", "package": state["package"]})
        answer = answer if isinstance(answer, dict) else {}
        package = {**state["package"], **({"recipient": answer["recipient"]} if answer.get("recipient") else {})}
        return {"decision": "send" if answer.get("approve") else "declined", "package": package, "status": "" if answer.get("approve") else "not_sent"}

    def send(state):
        package = state["package"]
        if not package.get("recipient"):
            return {"status": "apply_link_only"}
        key = re.sub(r"\W+", "-", package["job_id"])
        issues = check_send(package, allowed, True, mailer.sent(key))
        if issues:
            return {"status": "blocked", "log": [f"send_blocked {issue}" for issue in issues]}
        return {"status": "sent", "log": [f"sent {mailer.send(package, key)}"]}

    graph = StateGraph(State)
    for node in (parse_request, confirm_request, read_cv, fetch_jobs, analyze_gap, confirm_skills, build_resume, check_resume, review_resume, prepare_application, approve_send, send):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "parse_request")
    graph.add_edge("parse_request", "confirm_request")
    graph.add_edge("confirm_request", "read_cv")
    graph.add_edge("read_cv", "fetch_jobs")
    graph.add_conditional_edges("fetch_jobs", lambda s: END if s.get("status") == "no_jobs" else "analyze_gap", {END: END, "analyze_gap": "analyze_gap"})
    graph.add_edge("analyze_gap", "confirm_skills")
    graph.add_edge("confirm_skills", "build_resume")
    graph.add_edge("build_resume", "check_resume")
    graph.add_edge("check_resume", "review_resume")
    graph.add_conditional_edges("review_resume", lambda s: s["decision"], {"edit": "check_resume", "blocked": "review_resume", "approve": "prepare_application", "reject": END})
    graph.add_edge("prepare_application", "approve_send")
    graph.add_conditional_edges("approve_send", lambda s: s["decision"], {"send": "send", "declined": END})
    graph.add_edge("send", END)
    return graph.compile(checkpointer=checkpointer)
