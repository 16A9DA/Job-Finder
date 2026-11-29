import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from common import bucket, clip, clusters, scrub, split_name, text_key


def test_scrub_hides_contact_data():
    text = "Mail jane.doe@example.com, site https://example.com/cv, phone +1 415 555 0132 or 4155550132."
    out = scrub(text)
    assert "@" not in out and "http" not in out
    assert "[EMAIL]" in out and "[URL]" in out and out.count("[PHONE]") == 2


def test_scrub_keeps_years_and_tech_names():
    out = scrub("Worked 2016-2018 with ASP.NET and socket.io")
    assert "2016-2018" in out and "ASP.NET" in out and "socket.io" in out


def test_scrub_collapses_whitespace():
    assert scrub("a \n\t b   c") == "a b c"


def test_clip_cuts_at_a_whole_word():
    assert clip("alpha beta gamma", 12) == "alpha beta"
    assert clip("short", 50) == "short"


def test_text_key_ignores_case_and_punctuation():
    assert text_key("Senior Engineer, Acme!") == text_key("senior engineer acme")
    assert text_key("a resume") != text_key("another resume")


def test_split_is_deterministic_and_covers_all_buckets():
    assert all(split_name(f"group{i}") == split_name(f"group{i}") for i in range(50))
    assert 0 <= bucket("x") < 100
    names = [split_name(f"g{i}") for i in range(5000)]
    share = {n: names.count(n) / len(names) for n in ("train", "validation", "test")}
    assert 0.76 < share["train"] < 0.84 and 0.07 < share["validation"] < 0.13 and 0.07 < share["test"] < 0.13


def test_clusters_merge_near_copies_only():
    base = "python developer with django flask postgres experience building scalable web services"
    texts = {
        "a": base,
        "b": base + " today",
        "c": "nurse with ten years of pediatric ward experience and patient care",
        "d": "chef specialised in french cuisine pastry banquets and menu design",
        "e": "nurse with ten years of pediatric ward experience and patient care",
    }
    groups = clusters(texts, 0.9)
    assert groups["a"] == groups["b"]
    assert groups["c"] == groups["e"]
    assert len({groups["a"], groups["c"], groups["d"]}) == 3
