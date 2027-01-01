"""Generate shuffled language-review forms without showing the answer key."""

import argparse
import csv
import random
from pathlib import Path

from shared_computation import african, mandarin


def sample(seed):
    for r in african.panel(seed):
        i = int(r["world_id"].split("-")[-1])
        if i in (0, 1, 6, 7) and african.QUERIES.index(r["query"]) in (
            i % 4,
            (i + 1) % 4,
        ):
            yield r
    rows = mandarin.single(seed)[2]
    ids = list(dict.fromkeys(r["world_id"] for r in rows))
    for r in rows:
        if r["query"] == "visibility" and r["world_id"] == ids[0]:
            yield r
        if (
            r["template"] == "equal"
            and r["world_id"] == ids[3]
            and r["query"] in mandarin.QUERIES
        ):
            yield r
    for r in mandarin.two(seed):
        i = r["layout_pair"]
        if (
            i in (0, 5)
            and r["other_visible"] == bool(i)
            and r["event_index"] == 1 + int(r["together"])
            and r["template"] in ("equal", "think", "opaque", "search")
        ):
            yield r


def write(out, seed):
    out.mkdir(exist_ok=True, parents=True)
    records = list(sample(seed))
    random.Random(seed).shuffle(records)
    with (out / "key.csv").open("w") as key:
        writer = csv.writer(key, lineterminator="\n")
        writer.writerow(["id", "language", "render_id", "gold"])
        for lang in ["zh", *african.LANGUAGES]:
            with (out / f"{lang}.csv").open("w") as f:
                sheet = csv.writer(f, lineterminator="\n")
                sheet.writerow(
                    [
                        "id",
                        "story_and_question",
                        "answer",
                        "moves_and_witnesses",
                        "ambiguity",
                        "suggested_revision",
                    ]
                )
                for r in records:
                    if r["language"] == lang:
                        idx = r["prompt_checksum"][:12]
                        sheet.writerow([idx, r["text"], "", "", "", ""])
                        writer.writerow([idx, lang, r["render_id"], r["gold"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=30)
    args = parser.parse_args()
    write(args.out, args.seed)
