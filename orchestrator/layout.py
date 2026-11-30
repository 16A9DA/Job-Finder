import re

# the sections of the plain resume layout of the training data, with the headings that are recognised in a CV
HEADINGS = {
    "summary": r"summary|profile|objective|about me",
    "experience": r"work experience|professional experience|employment history|experience|employment",
    "education": r"education|academic background|qualifications",
    "skills": r"technical skills|key skills|core skills|technologies|tech stack|skills",
}
NAMES = "|".join(f"(?P<{key}>{pattern})" for key, pattern in HEADINGS.items())
# a heading is a line of its own, or a word followed by a colon
HEADING = re.compile(rf"(?im)^[ \t]*(?:{NAMES})[ \t]*:?[ \t]*$|(?:^|(?<=[.!?])[ \t]+)(?:{NAMES.replace('?P<', '?P<c_')})[ \t]*:[ \t]*")


def split_sections(text):
    marks = []
    for m in HEADING.finditer(text):
        key = next(k for k in HEADINGS if m.group(k) or m.group("c_" + k))
        marks.append((key, m.start(), m.end()))
    sections = {key: "" for key in HEADINGS}
    head = text[: marks[0][1]] if marks else text
    for i, (key, _, end) in enumerate(marks):
        stop = marks[i + 1][1] if i + 1 < len(marks) else len(text)
        sections[key] = (sections[key] + "\n" + text[end:stop]).strip()
    if head.strip():
        sections["summary"] = (head.strip() + " " + sections["summary"]).strip()
    return sections, bool(marks)


def units(block):
    # lines and bullets, or sentences when the text is one paragraph
    lines = [re.sub(r"^[-*•]\s*", "", l).strip() for l in block.splitlines() if l.strip()]
    if len(lines) > 1:
        return lines
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", block.strip()) if s.strip()]


def parse_cv(text):
    # returns the sections of the CV, and whether any heading was found
    sections, found = split_sections(text)
    jobs = []
    for block in re.split(r"\n\s*\n", sections["experience"]):
        parts = units(block)
        if parts:
            jobs.append(parts[0].rstrip(".") + "." + (" " + "; ".join(parts[1:]) if len(parts) > 1 else ""))
    skills = [s.strip().rstrip(".") for s in re.split(r"[,;|\n•]|\s-\s", sections["skills"]) if s.strip()]
    education = [re.sub(r"\s+", " ", l).strip().rstrip(".") for l in sections["education"].splitlines() if l.strip()]
    return {"summary": re.sub(r"\s+", " ", sections["summary"]).strip(), "experience": jobs, "education": education, "skills": skills}, found


def compose(cv):
    # the plain layout of the training data
    parts = []
    if cv["summary"]:
        parts.append("Summary\n" + cv["summary"])
    if cv["experience"]:
        parts.append("Experience\n" + "\n".join(cv["experience"]))
    if cv["education"]:
        parts.append("Education\n" + "\n".join(cv["education"]))
    if cv["skills"]:
        parts.append("Skills\n" + ", ".join(cv["skills"]))
    return "\n\n".join(parts)
