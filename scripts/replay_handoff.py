"""Replay archived English handoffs and vary response format on identical stories."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
import yaml

from shared_computation import model
from shared_computation.cache import save
from shared_computation.cli import check_run, preflight
from shared_computation.score import encode, score

COLORS = ["red", "blue", "green", "yellow", "black", "white"]


def records(folder, seed):
    raw = json.loads((folder / "pilot.json").read_text())
    events = json.loads((folder / "pilot2.json").read_text())
    ids = {r["i"] for r in events if r["k"] == 2 and r["mv"][0][0] != r["mv"][1][0]}
    if len(ids) != 55:
        raise ValueError("Expected 55 switched histories")
    for r in raw:
        if (
            r["k"] != 2
            or r["l"] != "en"
            or r["role"] != "observer"
            or r["i"] not in ids
        ):
            continue
        prompt = r["p"]
        order = list(r["boxes"])
        random.Random(seed + r["i"]).shuffle(order)
        options = "   ".join(
            f"{c}: {COLORS[j]}" for c, j in zip("ABC", order, strict=True)
        )
        instruction = "Answer with only the colour of the box, one word."
        if instruction not in prompt:
            raise ValueError("Unexpected prompt")
        for condition, text in [
            ("original", prompt),
            (
                "list",
                prompt + "\nAvailable colours: " + ", ".join(COLORS[j] for j in order),
            ),
            (
                "codes",
                prompt.replace(instruction, "Answer with a single letter.")
                + "\n"
                + options,
            ),
        ]:
            yield {
                "render_id": f"{r['i']}-{r['vis']}-{condition}",
                "world_id": r["i"],
                "visible": bool(r["vis"]),
                "condition": condition,
                "text": text,
                "gold": r["gold"],
                "archived": r["pred"],
                "order": order,
            }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=30)
    a = parser.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    data = list(records(a.folder, a.seed))
    if len({r["render_id"] for r in data}) != 330:
        raise ValueError("Missing archive rows")
    check_run(
        a.out,
        {
            "config": cfg,
            "seed": a.seed,
            "model": model.source(cfg),
            "inputs": hashlib.sha256(json.dumps(data).encode()).hexdigest(),
            "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        a.resume,
    )
    if not (a.out / "environment.json").exists():
        preflight(a.out)
    tok = model.tokenizer(cfg)
    net = model.load(cfg)
    options = [
        sorted(
            {
                tok.encode(s, add_special_tokens=False)[0]
                for s in (c, c.capitalize(), " " + c)
            }
        )
        for c in COLORS
    ]
    if len(set().union(*options)) != sum(map(len, options)):
        raise ValueError("Overlapping token candidates")
    results = []
    for i in range(0, len(data), 32):
        path = a.out / f"{i}.json"
        if not path.exists():
            batch = data[i : i + 32]
            encoded = [
                dict(
                    r,
                    spans={},
                    codes=list("ABC"),
                    gold="ABC"[r["order"].index(r["gold"])],
                )
                for r in batch
            ]
            encode(encoded, tok, 512)
            logits = (
                net(**model.inputs(encoded, tok, net.device), logits_to_keep=1)
                .logits[:, -1]
                .float()
            )
            labels = score(encoded, logits)
            colors = torch.stack(
                [logits[:, ids].amax(-1) for ids in options], 1
            ).tolist()
            for r, label, values in zip(batch, labels, colors, strict=True):
                if r["condition"] == "codes":
                    r["pred"] = r["order"]["ABC".index(label["pred"])]
                    r["logits"] = label["logits"]
                else:
                    r["pred"] = max(r["order"], key=values.__getitem__)
                    r["logits"] = [values[j] for j in r["order"]]
                r["correct"] = r["pred"] == r["gold"]
            save(path, batch)
        results.extend(json.loads(path.read_text()))
    summary = {}
    for c in ("original", "list", "codes"):
        sub = [r for r in results if r["condition"] == c]
        correct = [
            {r["world_id"] for r in sub if r["visible"] == v and r["correct"]}
            for v in (False, True)
        ]
        summary[c] = {
            "n": 55,
            "unseen": len(correct[0]),
            "seen": len(correct[1]),
            "both": len(correct[0] & correct[1]),
            "archive_agreement": sum(r["pred"] == r["archived"] for r in sub),
        }
    save(a.out / "summary.json", summary)
    save(
        a.out / "status.json",
        {
            "n": len(results),
            "path": "summary.json",
            "passed": None,
            "reason": "Pilot follow-up on archived switched movers",
        },
    )
    print(summary)


if __name__ == "__main__":
    main()
