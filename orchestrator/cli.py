import argparse
import json
import uuid
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from .graph import build_graph
from .jobs import GreenhouseJobs, StaticJobs
from .mailer import DryRunMailer
from .model_client import OllamaModel

HERE = Path(__file__).resolve().parent


def ask(payload):
    kind = payload["type"]
    if kind == "confirm_request":
        print(f"\nRole: {payload['role']!r}  Place: {payload['location']!r}")
        role = input("Role (Enter keeps it): ").strip()
        place = input("Place (Enter keeps it): ").strip()
        return {"confirm": True, **({"role": role} if role else {}), **({"location": place} if place else {})}
    if kind == "confirm_skills":
        print(f"\nJobs found for {payload['role']}:")
        for job in payload["jobs"]:
            print(f"  {job['id']}  {job['title']} at {job['company']}, {job['location']}  fit: {job['fit']}  skills the CV shows: {job['skills_in_cv']}")
        print("Skills the jobs ask for:", ", ".join(payload["requirements"]) or "none")
        print("Already in the CV:      ", ", ".join(payload["have"]) or "none")
        print("Missing:                ", ", ".join(payload["missing"]) or "none")
        confirmed = input("Missing skills that you do have (comma separated, Enter for none): ")
        target = input("Id of the job to apply for (Enter for the first): ").strip()
        return {"confirmed": [s.strip() for s in confirmed.split(",") if s.strip()], **({"target": target} if target else {})}
    if kind == "review_resume":
        print("\n--- resume ---\n" + payload["draft"] + "\n--- end ---")
        print("Issues:", ", ".join(payload["issues"]) or "none", "| blocking:", ", ".join(payload["blocking"]) or "none")
        for unit in payload["dropped"]:
            print("  missing in the resume:", unit)
        action = input("approve / edit / reject: ").strip().lower() or "reject"
        if action == "edit":
            return {"action": "edit", "text": Path(input("File with the edited resume: ").strip()).read_text()}
        return {"action": action}
    package = payload["package"]
    print(f"\nApplication to {package['company']}: {package['job']}\nRecipient: {package['recipient'] or 'none, the apply link is used'}\nLink: {package['url']}")
    return {"approve": input("Send (only saved to the outbox in the dry run)? yes / no: ").strip().lower() == "yes"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv", help="text file with the CV")
    parser.add_argument("--request", default="", help="what the person wants, for example: I want to apply for software engineer role in Hungary")
    parser.add_argument("--boards", default="", help="Greenhouse board names, comma separated")
    parser.add_argument("--jobs-file", help="JSON file with jobs, used instead of the Greenhouse boards")
    parser.add_argument("--allow", default="", help="allowed recipients: addresses or @domain, comma separated")
    parser.add_argument("--model", default="qwen3-career")
    parser.add_argument("--db", default=str(HERE / "checkpoints.sqlite"))
    parser.add_argument("--thread", help="id of an interrupted run to continue")
    args = parser.parse_args()

    config = {"configurable": {"thread_id": args.thread or uuid.uuid4().hex[:8]}}
    start = None if args.thread else {"request": args.request, "cv_text": Path(args.cv).read_text()}
    with SqliteSaver.from_conn_string(args.db) as saver:
        source = StaticJobs(json.loads(Path(args.jobs_file).read_text())) if args.jobs_file else GreenhouseJobs([b for b in args.boards.split(",") if b])
        graph = build_graph(OllamaModel(args.model), source, DryRunMailer(HERE / "outbox"), saver, allowed=[a for a in args.allow.split(",") if a])
        run_id = config["configurable"]["thread_id"]
        print("run id:", run_id)
        try:
            result = graph.invoke(start, config)
            while "__interrupt__" in result:
                result = graph.invoke(Command(resume=ask(result["__interrupt__"][0].value)), config)
        except (EOFError, KeyboardInterrupt):
            print(f"\nStopped. The run is saved, continue with: --thread {run_id}")
            return
        state = graph.get_state(config).values
    print("\nStatus:", state.get("status") or "finished", "| log:", state.get("log", []))


if __name__ == "__main__":
    main()
