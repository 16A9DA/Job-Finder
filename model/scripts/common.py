import hashlib
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

DATA = Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
MANIFESTS = DATA / "manifests"

SYSTEM = "You are a careful career assistant. Use only the information given."

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
# links in any letter case, and bare domains that have a path (behance.net/name), but not asp.net or socket.io
URL = re.compile(r"(?i)(?:https?://|www\.)\S+|\b(?:[a-z0-9-]+\.)+(?:com|org|net|io|ua|dev|me|co|ru|pl|de|uk|app|info|biz)/\S+")
# phone: needs 10 or more digits with optional separators, so years like 20162018 are not matched
PHONE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]?\d{4}(?!\d)")
# a bare run of exactly 10 digits is also a phone number
BARE_PHONE = re.compile(r"(?<!\d)\d{10}(?!\d)")
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
# CVs that point to a person: social handles and profiles
SOCIAL = re.compile(r"(?i)skype|telegram|t\.me/|linkedin|github\.com/|behance|facebook|instagram|whatsapp|viber")


def scrub(text):
    # hide emails, links and phone numbers, then fix spaces
    text = str(text)
    text = EMAIL.sub("[EMAIL]", text)
    text = URL.sub("[URL]", text)
    text = PHONE.sub("[PHONE]", text)
    text = BARE_PHONE.sub("[PHONE]", text)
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


def split_name(node):
    # 80 percent train, 10 percent validation, 10 percent test
    b = bucket(node)
    return "train" if b < 80 else "validation" if b < 90 else "test"


def clusters(texts, threshold=0.9):
    # groups texts that are near copies of each other (word cosine similarity)
    # texts: dict key -> text. returns dict key -> cluster id (the smallest key in the cluster)
    keys = list(texts)
    if len(keys) < 2:
        return {k: k for k in keys}
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, max_features=150000, sublinear_tf=True, dtype=np.float32)
    x = vec.fit_transform([texts[k] for k in keys]).tocsr()
    xt = x.T.tocsc()

    parent = list(range(len(keys)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for start in range(0, len(keys), 500):
        sim = (x[start : start + 500] @ xt).toarray()
        rows, cols = np.nonzero(sim >= threshold)
        for r, c in zip(rows, cols):
            a, b = find(start + r), find(c)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return {keys[i]: keys[find(i)] for i in range(len(keys))}
