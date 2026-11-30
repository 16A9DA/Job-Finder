import json
import urllib.request


def matches(job, role, location):
    # every word of the role must be in the title, the location is a part of the location text
    title = job["title"].lower()
    words = [w for w in role.lower().split() if len(w) > 1]
    place = (job.get("location") or "").lower()
    return all(w in title for w in words) and (not location or location.lower() in place)


class StaticJobs:
    # jobs from a list, used in tests and demonstrations
    def __init__(self, jobs):
        self.jobs = jobs

    def search(self, role, location):
        return [j for j in self.jobs if matches(j, role, location)]


def fetch_json(url):
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.load(response)


class GreenhouseJobs:
    # public job boards of Greenhouse, one board per company, read only
    URL = "https://boards-api.greenhouse.io/v1/boards/{board}/jobs?content=true"

    def __init__(self, boards, fetch=fetch_json):
        self.boards, self.fetch = boards, fetch

    def search(self, role, location):
        found = []
        for board in self.boards:
            try:
                data = self.fetch(self.URL.format(board=board))
            except OSError:
                continue
            for item in data.get("jobs", []):
                job = {
                    "id": f"{board}-{item['id']}",
                    "title": item.get("title", ""),
                    "company": item.get("company_name") or board,
                    "location": (item.get("location") or {}).get("name", ""),
                    "url": item.get("absolute_url", ""),
                    "apply_email": None,
                    "text": item.get("content", ""),
                }
                if matches(job, role, location):
                    found.append(job)
        return found
