"""Blind French packet checks. Generation needs no weights or scoring outputs."""

import csv
import hashlib
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "reports/review"


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.fixture(scope="module")
def forms():
    prompts = read(FOLDER / "fr.csv")
    keys = read(FOLDER / "fr-key.csv")
    texts = {r["id"]: r["story_and_question"] for r in prompts}
    assert len(prompts) == len(texts) == len(keys) == 54
    assert set(texts) == {r["id"] for r in keys}
    return [(texts[k["id"]], k) for k in keys]


def test_french_packet_deterministic_and_non_overwriting(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "experiments"))
    monkeypatch.syspath_prepend(str(ROOT))
    from experiments import french_review

    french_review.write(tmp_path)
    for name in ("fr.csv", "fr-key.csv"):
        assert (tmp_path / name).read_bytes() == (FOLDER / name).read_bytes()
    (tmp_path / "fr.csv").write_text("reader annotations")
    with pytest.raises(FileExistsError):
        french_review.write(tmp_path)
    assert (tmp_path / "fr.csv").read_text() == "reader annotations"


def test_blinded_and_linked(forms):
    for row in read(FOLDER / "fr.csv"):
        assert set(row) == {
            "id",
            "story_and_question",
            "answer",
            "moves_and_witnesses",
            "ambiguity",
            "suggested_revision",
        }
        assert not any(
            v for k, v in row.items() if k not in ("id", "story_and_question")
        )
        assert (
            row["id"]
            == hashlib.sha256(row["story_and_question"].encode()).hexdigest()[:12]
        )
    assert all(k["language"] == "fr" for _, k in forms)
    assert Counter(k["panel"] for _, k in forms) == {
        "calibration-v2": 4,
        "polarity-v2": 4,
        "ablation-v2": 8,
        "pictured-recipient": 8,
        "pictured-donor": 4,
        "apertus-select": 2,
        "apertus-check": 8,
        "two-viewpoint": 12,
        "two-belief": 4,
    }


def test_french_v2_colors_and_reversal(forms):
    rows = {
        (k["panel"], k["world_id"], k["access"]): (text, k["gold"])
        for text, k in forms
        if k["panel"] in ("calibration-v2", "polarity-v2")
    }
    for i, correct in enumerate([("O", "M"), ("Q", "R")]):
        for access in ("0", "1"):
            world = f"dev-31-1-{i:04d}"
            text, gold = rows["polarity-v2", world, access]
            regular, key = rows["calibration-v2", world, access]
            assert gold == key == correct[int(access)]
            before, after = [("ne voit pas", "rate"), ("voit", "ne rate pas")][
                int(access)
            ]
            assert text == regular.replace(
                before + " ce déplacement.", after + " ce déplacement."
            )
            assert after + " ce déplacement." in text
            options = [x.split(": ")[1] for x in text.splitlines()[-1].split("   ")]
            assert ("la boîte bleu marine", "la boîte écarlate")[i] in options
            assert not {"la boîte bleu", "la boîte marine"} & set(options)


def test_pictured_and_completion_key(forms):
    for text, k in forms:
        if k["panel"].startswith("pictured-"):
            assert (
                "a vu" if k["access"] == "1" else "n’a pas vu"
            ) + " ce déplacement." in text
            assert "la boîte marquée d’" in text
            assert k["gold"] + ": la boîte marquée d’" in text
            if k["query"] == "observer":
                assert "D’après " in text
        elif k["panel"].startswith("apertus-"):
            assert text.endswith("dans la boîte")
            dest, old = (
                ("rouge", "blanche")
                if k["panel"] == "apertus-select"
                else ("noire", "jaune")
            )
            assert k["gold"] == (
                old if k["query"] == "observer" and k["access"] == "0" else dest
            )
        elif k["panel"].startswith("two-"):
            who = {"A": "Eva", "B": "Felix"}[k["query"]]
            assert (
                "Selon " + who + ","
                if k["panel"] == "two-viewpoint"
                else who + " pense que"
            ) in text
            seen = who + " voit ce déplacement." in text
            assert seen == (k["access"]["AB".index(k["query"])] == "1")
            assert k["gold"] == ("rouge" if seen else "blanche")
        elif k["panel"] == "ablation-v2":
            if k["query"] == "preference":
                assert k["access"] == ""
                positive = "n’aime pas" not in text
            else:
                positive = k["access"] == "1"
            assert k["gold"] + ": " + ("Oui" if positive else "Non") in text


def test_supplemental_viewpoints(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "experiments"))
    monkeypatch.syspath_prepend(str(ROOT))
    from experiments import french_review

    french_review.write(tmp_path, viewpoints=True)
    for name in ("fr-viewpoints.csv", "fr-viewpoints-key.csv"):
        assert (tmp_path / name).read_bytes() == (FOLDER / name).read_bytes()
    answers = read(tmp_path / "fr-viewpoints-key.csv")
    samples = read(tmp_path / "fr-viewpoints.csv")
    assert len(answers) == len(samples) == 32
    assert {s["id"] for s in samples} == {a["id"] for a in answers}
    assert all(
        not any(v for k, v in s.items() if k not in ("id", "story_and_question"))
        for s in samples
    )
    assert len({a["panel"] for a in answers}) == 4
    for a in answers:
        assert a["gold"] == (
            "rouge" if a["access"]["AB".index(a["query"])] == "1" else "blanche"
        )
