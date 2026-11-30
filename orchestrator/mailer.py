import json
from pathlib import Path


class DryRunMailer:
    # nothing leaves the machine, a message is written to a file, one file per key
    def __init__(self, folder):
        self.folder = Path(folder)

    def sent(self, key):
        return (self.folder / f"{key}.json").exists()

    def send(self, package, key):
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{key}.json"
        if path.exists():
            raise FileExistsError(key)
        path.write_text(json.dumps(package, indent=1, ensure_ascii=False))
        return str(path)
