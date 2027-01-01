import json
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from shared_computation import external
from shared_computation.language_screen import summarize


def test_reading_matching(tmp_path, monkeypatch):
    monkeypatch.setattr(external, "PATH", tmp_path)
    for lang, code in external.LANGS.items():
        rows = []
        for i in range(900):
            rows.append(
                {
                    "link": str(i // 2),
                    "question_number": i % 2,
                    "correct_answer_num": 1 + i % 4,
                    "question": str(i),
                    "flores_passage": str(i // 2),
                    **{f"mc_answer{j}": str(j) for j in range(1, 5)},
                }
            )
        if lang == "yo":
            rows.reverse()
        (tmp_path / (code + ".jsonl")).write_text("\n".join(map(json.dumps, rows)))
    items = list(external.reading(30))
    assert len(items) == 480
    assert Counter(r["gold"] for r in items) == dict.fromkeys("ABCD", 120)
    assert len({r["text"] for r in items}) == 96
    assert len({r["text"].splitlines()[1] for r in items}) == 96
    file = tmp_path / "yor_Latn.jsonl"
    file.write_text(file.read_text().split("\n", 1)[1])
    with pytest.raises(ValueError, match="Unmatched"):
        list(external.reading(30))


def test_matched_effects(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    from language_report import contrast

    df = pd.DataFrame(
        [
            {"layout_pair": i, "flag": flag, "correct": not flag or i == 0}
            for i in range(4)
            for flag in (False, True)
        ]
    )
    result = contrast(df, "flag", [])
    assert result["losses"] == 3 and result["gap"] == -0.75 and result["clusters"] == 4
    with pytest.raises(ValueError, match="Incomplete"):
        contrast(df.iloc[:-1], "flag", [])


def test_code_remapping(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    from answer_format import panels

    rows = list(panels(30))
    assert len(rows) == len({r["render_id"] for r in rows}) == 4352
    answers = {}
    for r in rows:
        key = r["language"], r["world_id"], r["query"], r["visible"]
        answer = r["code_to_index"][r["gold"]]
        assert answers.setdefault(key, answer) == answer
        if key[0] == "zh":
            assert ("有没有" in r["text"]) == r["template"].startswith("youmeiyou")
            assert (": 没看到" in r["text"]) == ("echo" in r["template"])
            assert answer == int(not r["visible"])
    data = [
        dict(r, correct=r["visible"], top_correct=False, tokens=50, outside=0.1)
        for r in rows
    ]
    table = summarize(data)
    assert (table.both == 0).all() and (table.seen == table.pairs).all()
    with pytest.raises(ValueError, match="Missing pairs"):
        summarize(data[:-1])


def test_reminders(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    from reminders import panels

    rows = list(panels(30))
    assert len(rows) == len({r["render_id"] for r in rows}) == 1824
    for r in rows:
        lines = r["text"].splitlines()
        if r["language"] != "zh":
            assert lines[0].endswith(lines[-1]) and lines[0] != lines[-1]
        elif r["template"].endswith("named"):
            for name in ("mover", "object"):
                assert r["text"][slice(*r["spans"][name])] in lines[-2]
