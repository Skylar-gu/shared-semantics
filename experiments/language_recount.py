"""Reconcile blind machine annotations and generate additional unlabelled review rows."""

import argparse
import csv
import hashlib
import random
from collections import Counter
from pathlib import Path
from unicodedata import normalize

from experiments import kiswahili
from shared_computation import african
from shared_computation.generate import worlds

ORIGINAL = Path("reports/review")
NOTES = Path("reports/evidence/dec31/language")


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def expected(w, r):
    lang = r["language"]
    names = [african.NAMES[lang][i] for i in w["agents"]]
    colors = [african.COLORS[lang][i].removeprefix("ya ") for i in w["locations"]]
    v = r["visible"]
    event = w["variants"][str(int(v))]["events"][0]
    m, o, d = event["mover"], event["object"], event["destination"]
    q = r["query"]
    who = "physical" if q == "physical" else names[m if q == "mover" else 1 - m]
    answer = (
        d
        if q in ("mover", "physical") or (v and q == "observer")
        else w["initial"][o if q == "observer" else 1 - o]
    )
    code = w["codes"][w["choice_order"].index(answer)]
    if code != r["gold"]:
        raise ValueError("Answer reconstruction mismatch")
    return {
        "answer": code,
        "mover": names[m],
        "observer": names[1 - m],
        "visible": str(int(v)),
        "item": african.OBJECTS[lang][w["objects"][o]],
        "origin": colors[w["initial"][o]],
        "destination": colors[d],
        "perspective": who,
    }


def recount(lang, rows, story):
    blind = read(NOTES / f"{lang}-machine.csv")
    samples = read(ORIGINAL / f"{lang}.csv")
    by_id = {r["prompt_checksum"][:12]: r for r in rows}
    keys = {
        r["id"]: r["gold"] for r in read(ORIGINAL / "key.csv") if r["language"] == lang
    }
    if not (
        len(samples) == len(blind) == len(keys) == 16 and len(by_id) == len(rows) == 768
    ):
        raise ValueError("Unexpected count")
    for record in samples:
        idx = record["id"]
        if (
            hashlib.sha256(record["story_and_question"].encode()).hexdigest()[:12]
            != idx
            or record["story_and_question"] != by_id[idx]["text"]
        ):
            raise ValueError("Changed review prompt")
    if set(keys) != {r["id"] for r in blind} or set(keys) != {r["id"] for r in samples}:
        raise ValueError("Unpaired machine responses")
    for a in blind:
        r = by_id[a["id"]]
        truth = expected(story[r["world_id"]], r)
        if truth["answer"] != keys[a["id"]]:
            raise ValueError("Wrong scoring key")
        scores = {
            k: int(normalize("NFC", a[k]) == normalize("NFC", v))
            for k, v in truth.items()
        }
        yield {
            "id": a["id"],
            "language": lang,
            "world": r["world_id"],
            "query": r["query"],
            **scores,
            "all_fields": int(all(scores.values())),
            "differences": " | ".join(
                f"{k} {a[k]} vs {truth[k]}" for k in scores if not scores[k]
            ),
        }


def supplement(lang, rows, world):
    # Cover missing destination terms with complete changed observer pairs.
    reviewed = {r["id"] for r in read(ORIGINAL / f"{lang}.csv")}
    used = {
        expected(world[r["world_id"]], r)["destination"]
        for r in rows
        if r["prompt_checksum"][:12] in reviewed
    }
    new = {}
    for r in rows:
        dest = expected(world[r["world_id"]], r)["destination"]
        if dest not in used:
            new.setdefault(dest, r["world_id"])
    if len(new) != 2:
        raise ValueError("Check prior coverage")
    selected = set(new.values())
    extra = [
        r
        for r in rows
        if r["world_id"] in selected and r["query"] in ("observer", "physical")
    ]
    if lang == "sw":
        extra.extend(
            r
            for r in kiswahili.panels(30)
            if r["world_id"] in selected
            and r["query"] == "observer"
            and r["template"] in ("named-sw", "short-sw")
        )
    random.Random(31).shuffle(extra)
    return extra


def score_supplement(key, notes):
    responses = []
    for lang in african.LANGUAGES:
        responses.extend(read(notes / f"{lang}-extra-machine.csv"))
    indexed = {r["id"]: r for r in responses}
    if set(indexed) != {k["id"] for k in key} or len(key) != len(responses):
        raise ValueError("Incomplete supplement")
    for truth in key:
        scores = {
            k: int(normalize("NFC", indexed[truth["id"]][k]) == normalize("NFC", v))
            for k, v in truth.items()
            if k not in ("language", "id")
        }
        yield {
            "id": truth["id"],
            "language": truth["language"],
            **scores,
            "all_fields": int(all(scores.values())),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    story = {w["world_id"]: w for w in worlds(30)}
    observations = []
    key = []
    for lang in african.LANGUAGES:
        rows = [r for r in african.panel(30) if r["language"] == lang]
        results = list(recount(lang, rows, story))
        print(lang, len(results), Counter(r["all_fields"] for r in results))
        observations.extend(results)
        questions = []
        for r in supplement(lang, rows, story):
            idx = r["prompt_checksum"][:12]
            questions.append(
                {
                    "id": idx,
                    "story_and_question": r["text"],
                    "answer": "",
                    "moves_and_witnesses": "",
                    "ambiguity": "",
                    "suggested_revision": "",
                }
            )
            key.append(
                {"language": lang, "id": idx, **expected(story[r["world_id"]], r)}
            )
        write(args.out / f"{lang}-supplement.csv", questions)
    write(args.out / "agreement.csv", observations)
    write(args.out / "supplement-key.csv", key)
    if all(
        (NOTES / f"{lang}-extra-machine.csv").exists() for lang in african.LANGUAGES
    ):
        write(args.out / "supplement-agreement.csv", list(score_supplement(key, NOTES)))


if __name__ == "__main__":
    main()
