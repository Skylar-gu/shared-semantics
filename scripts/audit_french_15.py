"""Recount French control changes directly from the archived A100 JSON shards."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

IDS = [f"pictured-dev-93-recipient-{i:03d}" for i in range(48, 96)]
ARMS = {
    "en": "en-fr-opposite",
    "fr": "fr-fr-opposite",
    "zh": "zh-fr-opposite",
    "fixed": "fr-fr-fixed",
}


def require(test, label):
    if not test:
        raise ValueError(label)


def index(rows):
    selected = [r for r in rows if r["query"] == "unrelated" and r["world_id"] in IDS]
    keyed = {(r["world_id"], r["visible"]): r for r in selected}
    require(
        len(selected) == 96
        and set(keyed) == {(i, v) for i in IDS for v in (False, True)},
        "Missing or duplicate controls",
    )
    return keyed


def choice(row, prompt, gold):
    codes = prompt["codes"]
    scores = row["logits"]
    require(
        row["render_id"] == prompt["render_id"]
        and row["codes"] == codes
        and row["gold"] == gold,
        "Wrong prompt or key",
    )
    require(
        len(scores) == 3 and scores.count(max(scores)) == 1, "Invalid or tied choice"
    )
    k = scores.index(max(scores))
    margin = scores[codes.index(gold)] - max(
        s for c, s in zip(codes, scores, strict=True) if c != gold
    )
    require(
        row["pred"] == codes[k] and row["margin"] == margin, "Invalid choice or margin"
    )
    return codes[k], margin


def audit(run):
    worlds, links, panel = json.loads((run / "recipient-fr-panel.json").read_text())
    worlds = {w["world_id"]: w for w in worlds}
    prompts = index(panel)
    clean = index(json.loads((run / "recipient-fr-clean.json").read_text()))
    sources = {
        k: index(
            r
            for start in range(384, 768, 32)
            for r in json.loads((run / folder / f"{start:04d}.json").read_text())
        )
        for k, folder in ARMS.items()
    }
    for (wid, v), prompt in sorted(prompts.items()):
        world = worlds[wid]
        (event,) = world["variants"][str(int(v))]["events"]
        initial, obj = world["initial"], event["object"]
        origin, stationary = initial[obj], initial[1 - obj]
        mapping = dict(zip(world["codes"], world["choice_order"], strict=True))
        require(
            mapping == prompt["code_to_index"]
            and event["visible"] == v
            and origin != event["destination"],
            "Invalid move or options",
        )
        gold = next(code for code, k in mapping.items() if k == stationary)
        text = prompt["text"]
        require(
            hashlib.sha256(text.encode()).hexdigest() == prompt["prompt_checksum"],
            "Altered text",
        )
        other = prompts[wid, not v]
        require(
            prompts[wid, False]["text"].replace(
                " n’a pas vu ce déplacement.", " a vu ce déplacement."
            )
            == prompts[wid, True]["text"],
            "Pair differs outside visibility",
        )
        before, margin = choice(clean[wid, v], prompt, gold)
        natural, _ = choice(clean[wid, not v], other, gold)
        answers = {}
        for arm, records in sources.items():
            r = records[wid, v]
            require(
                f"{r['source']}-{r['target']}-{r['arm']}" == ARMS[arm]
                and r["donor"] == links[wid]
                and r["donor_visible"] == (None if arm == "fixed" else not v),
                "Wrong donor or arm",
            )
            require(
                r["clean_logits"] == clean[wid, v]["logits"]
                and r["prompt_checksum"] == prompt["prompt_checksum"]
                and r["cf_gold"] == gold,
                "Baseline mismatch",
            )
            answers[arm], answers[f"{arm}_margin"] = choice(r, prompt, gold)
        require(len({answers[k] for k in ARMS}) == 1, "Edited choices differ")

        def field(name, text=text, prompt=prompt):
            return text[slice(*prompt["spans"][name])]

        require(
            field("object") == field(f"obj{obj}")
            and field("item") == field(f"obj{1 - obj}"),
            "Mismatched object",
        )
        yield {
            "render_id": prompt["render_id"],
            "world_id": wid,
            "visible": v,
            "observer": field("observer"),
            "moved": field("object"),
            "asked": field("item"),
            "shared_box": stationary == event["destination"],
            "origin_code": next(code for code, k in mapping.items() if k == origin),
            "gold": gold,
            "clean": before,
            "clean_margin": margin,
            **answers,
            "opposite_text_clean": natural,
            "prompt": text,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = list(audit(args.run))
    flips = [r for r in rows if r["clean"] != r["fr"]]
    require(
        len(flips) == 15 and len({r["world_id"] for r in flips}) == 10,
        "Unexpected change count",
    )
    for label, group in [("All", rows), ("Changed", flips)]:
        print(
            label,
            len(group),
            "shared box",
            sum(r["shared_box"] for r in group),
            "strict correct before / after",
            sum(r["clean"] == r["gold"] for r in group),
            sum(r["fr"] == r["gold"] for r in group),
            "edited matches opposite text",
            sum(r["fr"] == r["opposite_text_clean"] for r in group),
            "original choices differ by visibility",
            sum(r["clean"] != r["opposite_text_clean"] for r in group),
        )
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flips[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(flips)


if __name__ == "__main__":
    main()
