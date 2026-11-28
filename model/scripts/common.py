import hashlib
import re
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
MANIFESTS = DATA / "manifests"

SYSTEM = "You are a careful career assistant. Use only the information given."

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
URL = re.compile(r"(?:https?://|www\.)\S+")
# phone: needs 10 or more digits with optional separators, so years like 20162018 are not matched
PHONE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]?\d{4}(?!\d)")
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def scrub(text):
    # hide emails, links and phone numbers, then fix spaces
    text = str(text)
    text = EMAIL.sub("[EMAIL]", text)
    text = URL.sub("[URL]", text)
    text = PHONE.sub("[PHONE]", text)
    text = CONTROL.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def clip(text, limit):
    # cut long text at a whole word
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0]


def text_key(text, n=200):
    # same resume in two datasets gets the same key, so both land in one split
    squashed = re.sub(r"[^a-z0-9]", "", str(text).lower())[:n]
    return hashlib.sha1(squashed.encode()).hexdigest()


def bucket(group_key):
    # number 0 to 99 from the key, no randomness so the split repeats
    return int(hashlib.sha1(str(group_key).encode()).hexdigest(), 16) % 100
