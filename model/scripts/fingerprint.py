import hashlib
import json
import sys

from common import MANIFESTS, PROCESSED

FILE = MANIFESTS / "processed_hashes.json"


def hashes():
    out = {}
    for name in ("train", "validation", "test"):
        path = PROCESSED / f"{name}.jsonl"
        out[name] = {"lines": sum(1 for _ in open(path)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return out


if __name__ == "__main__":
    now = hashes()
    if sys.argv[1:] == ["write"]:
        FILE.write_text(json.dumps(now, indent=2) + "\n")
        print("saved", {k: v["lines"] for k, v in now.items()})
    else:
        saved = json.loads(FILE.read_text())
        for name in now:
            same = now[name]["sha256"] == saved[name]["sha256"]
            print(f"{name}: {now[name]['lines']} lines (expected {saved[name]['lines']}) {'identical' if same else 'DIFFERENT'}")
        sys.exit(0 if all(now[n]["sha256"] == saved[n]["sha256"] for n in now) else 1)
