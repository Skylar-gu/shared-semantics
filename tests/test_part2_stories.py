"""Semantic invariants of the exploratory two-witness assignment swap."""

from collections import Counter
from itertools import permutations
from pathlib import Path


def test_part2_split_and_roles(monkeypatch):
    monkeypatch.syspath_prepend(str(Path.cwd()))
    from experiments import part2_stories as p
    from experiments import proposal

    names = {lang: set(items.split()) for lang, items in proposal.NAMES.items()}
    worlds = set()
    for split in p.SPLITS:
        stories = list(p.episodes(split))
        assert stories == list(p.episodes(split))
        assert len(stories) == len({s["text"] for s in stories}) == 1152
        assert len({s["render_id"] for s in stories}) == len(stories)
        ids = {s["world_id"] for s in stories}
        assert len(ids) == 96 and not (ids & worlds)
        worlds.update(ids)
        for lang in p.NAMES:
            local = [s for s in stories if s["language"] == lang]
            assert {s["world_id"] for s in local} == ids
            people = set()
            for role in range(3):
                counts = Counter(s["agents"][role] for s in local)
                assert len(counts) == 4 and set(counts.values()) == {96}
                people.update(counts)
            assert not (people & names[lang])
            names[lang].update(people)
            assert Counter(
                tuple(s["opening"].index(n) for n in s["agents"]) for s in local
            ) == {idx: 64 for idx in permutations(range(3))}
            for field in ("physical", "mover", "observer", "other", "unrelated"):
                assert Counter(s[field] for s in local) == {0: 192, 1: 192}


def test_part2_oracle_and_word_control(monkeypatch):
    monkeypatch.syspath_prepend(str(Path.cwd()))
    from experiments import part2_stories as p

    for split in p.SPLITS:
        episodes = list(p.episodes(split))
        prompts = list(p.prompts(episodes))
        assert len(prompts) == len({r["render_id"] for r in prompts}) == 5760
        for r in prompts:
            assert r["text"].startswith(r["story"])
            assert r["gold"] == r["codes"][r[r["query"]]]
        for k in range(0, len(episodes), 4):
            rows = episodes[k : k + 4]
            assert {(s["last"], s["visible"]) for s in rows} == {
                (False, False),
                (False, True),
                (True, False),
                (True, True),
            }
            assert len({s["world_id"] for s in rows}) == 1
            assert len({tuple(sorted(s["text"])) for s in rows}) == 1
            assert len({s["text"][: s["spans"]["clause"][0]] for s in rows}) == 1
            assert len({(s["physical"], s["mover"], s["unrelated"]) for s in rows}) == 1
            for r in rows:
                a, b, c = r["agents"]
                text = r["text"]
                spans = {
                    key: text[slice(*bounds)] for key, bounds in r["spans"].items()
                }
                assert spans["name"] == a and spans["target"].startswith(a)
                assert spans["other"].startswith(b)
                assert spans["predicate"] == p.CUES[r["language"]][0][r["visible"]]
                assert p.CUES[r["language"]][0][not r["visible"]] in spans["other"]
                assert spans["clause"].endswith(
                    spans["target"] if r["last"] == r["visible"] else spans["other"]
                )
                assert text.endswith(spans["clause"])
                assert all(text.count(agent) == 2 for agent in (a, b, c))
                destination = r["physical"]
                assert r["mover"] == destination
                assert r["observer"] == (
                    destination if r["visible"] else 1 - destination
                )
                assert r["other"] == (1 - destination if r["visible"] else destination)
