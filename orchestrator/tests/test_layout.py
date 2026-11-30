from orchestrator.layout import compose, parse_cv

PARAGRAPH = (
    "Alex Example. Software engineer with five years of experience. "
    "Experience: Software Engineer at Acme Ltd, 2019 to 2024. Built services in Python. Wrote SQL reports. "
    "Education: BSc Computer Science, Budapest University. Skills: Python, SQL, Git."
)
LINES = """Jane Doe
Backend developer

EXPERIENCE
Backend Developer at Foo Ltd, 2020 to 2024
- Built APIs in Go
- Reduced latency by 30%

Junior Developer at Bar Kft, 2018 to 2020
- Wrote tests

EDUCATION
MSc Computer Science, ELTE

SKILLS
Go, PostgreSQL | Docker
"""


def test_a_paragraph_cv_is_put_into_the_training_layout():
    cv, found = parse_cv(PARAGRAPH)
    assert found
    assert compose(cv) == (
        "Summary\nAlex Example. Software engineer with five years of experience.\n\n"
        "Experience\nSoftware Engineer at Acme Ltd, 2019 to 2024. Built services in Python.; Wrote SQL reports.\n\n"
        "Education\nBSc Computer Science, Budapest University\n\n"
        "Skills\nPython, SQL, Git"
    )


def test_a_cv_with_headings_and_bullets_gives_one_line_per_job():
    cv, found = parse_cv(LINES)
    assert found and cv["skills"] == ["Go", "PostgreSQL", "Docker"]
    assert cv["experience"] == ["Backend Developer at Foo Ltd, 2020 to 2024. Built APIs in Go; Reduced latency by 30%", "Junior Developer at Bar Kft, 2018 to 2020. Wrote tests"]
    assert cv["education"] == ["MSc Computer Science, ELTE"]


def test_text_without_headings_is_reported():
    assert parse_cv("A short note without headings.")[1] is False
