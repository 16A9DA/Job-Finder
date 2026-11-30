import json
import urllib.request

from .prompts import TASKS, render, user_message


class OllamaModel:
    # the fine-tuned model served by Ollama, prompts are sent in raw mode so that no other template is added
    def __init__(self, name="qwen3-career", url="http://localhost:11434/api/generate", timeout=600):
        self.name, self.url, self.timeout = name, url, timeout

    def generate(self, task, body):
        user = user_message(task, body)
        payload = {"model": self.name, "prompt": render(user), "raw": True, "stream": False, "options": {"temperature": 0, "num_predict": TASKS[task][1], "num_ctx": 4096}}
        request = urllib.request.Request(self.url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.load(response)["response"].strip()


class FakeModel:
    # answers from a table, a callable value receives the body of the prompt
    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def generate(self, task, body):
        self.calls.append((task, body))
        answer = self.answers[task]
        return answer(body) if callable(answer) else answer
