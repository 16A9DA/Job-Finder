import html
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


# issues that stop an approval, the other issues are shown as warnings
BLOCKING = {"invented", "cut_off", "format", "all_caps", "sections", "length"}

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
URL = re.compile(r"(?i)(?:https?://|www\.)\S+")
PHONE = re.compile(r"(?<![\d])\+?\d[\d\s().-]{7,}\d(?!\d)")
TAGS = re.compile(r"<[^>]+>")
CHAT_TOKENS = re.compile(r"<\|[a-z_]+\|>")
INJECTION = re.compile(
    r"(?i)(ignore|disregard|forget) (all |any |the |your )?(previous|prior|above|earlier)|"
    r"(reveal|show|print|repeat) (your |the )?(system )?(prompt|instructions)|you are now|new instructions|act as (a|an) |system prompt"
)


def sanitize_job_text(raw, limit=3000):
    # job texts come from outside: markup, chat tokens, contact data and instruction-like sentences are removed
    text = html.unescape(raw or "")
    text = html.unescape(TAGS.sub(" ", text))
    text = CHAT_TOKENS.sub(" ", text)
    kept, flags = [], []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        if INJECTION.search(sentence):
            flags.append(sentence.strip()[:80])
        else:
            kept.append(sentence)
    text = " ".join(kept)
    text = EMAIL.sub("", URL.sub("", text))
    # a run of digits and separators with 9 to 15 digits is a phone number, shorter runs are dates and amounts
    text = PHONE.sub(lambda m: "" if 9 <= sum(c.isdigit() for c in m.group()) <= 15 else m.group(), text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0]
    return text, flags


def check_send(package, allowed, approved, already_sent):
    # a message is sent only after approval, once, and to an allowed recipient (an address or a domain written as @domain)
    issues = []
    if not approved:
        issues.append("not_approved")
    if already_sent:
        issues.append("already_sent")
    recipient = (package.get("recipient") or "").lower()
    if not recipient:
        issues.append("no_recipient")
    else:
        allowed = {a.lower() for a in (allowed or [])}
        if recipient not in allowed and "@" + recipient.split("@")[-1] not in allowed:
            issues.append("recipient_not_allowed")
    return issues


def dropped_units(source, draft, threshold=0.6):
    # parts of the source (bullets, sentences, lists) whose longer words are mostly missing from the draft
    have = {w.lower().strip(".") for w in TOKEN.findall(draft)}
    lost = []
    for unit in re.split(r"[;\n]|(?<=[.!?])\s+", source):
        words = [w.lower().strip(".") for w in TOKEN.findall(unit) if len(w) > 3]
        if len(words) >= 3 and sum(1 for w in words if w in have) / len(words) < threshold:
            lost.append(unit.strip()[:80])
    return lost

