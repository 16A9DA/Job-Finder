import re

TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9+#.&/-]*")
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
HEADINGS = {"SUMMARY", "EXPERIENCE", "EDUCATION", "SKILLS", "PROJECTS"}
COMMON = {"to", "and", "or", "of", "in", "at", "the", "a", "an", "for", "with", "from", "on", "by", "present", "current", "till", "until", "since", "ongoing"}
FIRST_PERSON = re.compile(r"\b(I|My|my|me)\b")
FILLER = ("responsible for", "hard working", "hardworking", "team player", "detail oriented", "detail-oriented", "results-oriented", "self-motivated")
# word range of a valid answer per task
WORDS = {"resume_generation": (60, 520), "resume_improvement": (60, 520), "profile_summary": (20, 90)}


def squash(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def vocab(text):
    out = set()
    for t in TOKEN.findall(text):
        t = t.lower().strip(".")
        out.add(t)
        out.add(squash(t))
        out.update(x for x in re.split(r"[/&-]", t) if x)
    return out


def invented(output, source):
    known = vocab(source)
    toks = list(TOKEN.finditer(output))
    bad = []
    for i, m in enumerate(toks):
        tok = m.group()
        low = tok.strip(".").lower()
        nxt = squash(low + toks[i + 1].group()) if i + 1 < len(toks) else ""
        prev = squash(toks[i - 1].group() + low) if i else ""
        if tok in HEADINGS or low in COMMON or low in known or squash(low) in known or nxt in known or prev in known:
            continue
        if any(x in known for x in re.split(r"[/&-]", low) if x):
            continue
        before = output[max(0, m.start() - 2) : m.start()]
        sentence_start = m.start() == 0 or before.endswith(("\n", "- ", ". ", ": ")) or before.strip() == ""
        capital = tok[0].isupper() and tok[1:].islower()
        if (capital and sentence_start) or (not capital and tok.islower()):
            continue
        bad.append(tok)
    nums = set(NUMBER.findall(source))
    bad += [n for n in NUMBER.findall(output) if n not in nums]
    return bad


def check_text(task, pred, user, cut_off, words=None):
    reasons = []
    low = pred.lower()
    lo, hi = words or WORDS[task]
    if cut_off:
        reasons.append("cut_off")
    if not lo <= len(pred.split()) <= hi:
        reasons.append("length")
    if "```" in pred or "**" in pred or "<think" in low:
        reasons.append("format")
    letters = [ch for ch in pred if ch.isalpha()]
    if letters and sum(ch.isupper() for ch in letters) / len(letters) > 0.5:
        reasons.append("all_caps")
    if FIRST_PERSON.search(pred):
        reasons.append("first_person")
    if any(x in low for x in FILLER):
        reasons.append("filler")
    if task == "profile_summary":
        if any(l.lstrip().startswith(("-", "*")) for l in pred.splitlines()):
            reasons.append("bullets")
    else:
        if not {"SUMMARY", "EXPERIENCE", "SKILLS"} <= {l.strip() for l in pred.splitlines()}:
            reasons.append("sections")
        if "- " not in pred:
            reasons.append("no_bullets")
    if "all_caps" not in reasons and invented(pred, user.split(":\n", 1)[1]):
        reasons.append("invented")
    return reasons
