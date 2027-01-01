"""Exploratory paired prompt diagnostics on pilot worlds only."""

import json
from copy import deepcopy
from hashlib import sha256

import pandas as pd
import torch

from .cache import atomic, save
from .generate import worlds
from .model import inputs
from .render import render
from .score import encode, score
from .world import answers, replay

ROOM = {
    "en": ["{a} is out of the room.", "{a} is in the room, watching."],
    "fr": ["{a} est hors de la pièce.", "{a} est dans la pièce et regarde."],
    "zh": ["{a}不在房间里。", "{a}在房间里看着。"],
}
# Hold the lexical description fixed in both orders by explicitly numbering the move.
ACTION = {"en": "Move 1: ", "fr": "Déplacement 1 : ", "zh": "移动1："}
SEE = {
    "en": ["{a} does not see move 1.", "{a} sees move 1."],
    "fr": ["{a} ne voit pas le déplacement 1.", "{a} voit le déplacement 1."],
    "zh": ["{a}没有看到移动1。", "{a}看到了移动1。"],
}
OPTIONS = {
    "en": ["saw the move", "did not see the move", "unknown"],
    "fr": ["a vu le déplacement", "n’a pas vu le déplacement", "on ne sait pas"],
    "zh": ["看到了这次移动", "没有看到这次移动", "无法确定"],
}


def handoff(w):
    # First move made by final observer. Match the entire final event, including
    # origin and destination. The initial location is the third box.
    w = deepcopy(w)
    last = w["variants"]["0"]["events"][0]
    obj = last["object"]
    first = dict(
        last, mover=1 - last["mover"], visible=True, destination=w["initial"][obj]
    )
    w["initial"][obj] = 3 - last["destination"] - first["destination"]
    for variant in w["variants"].values():
        seq = [first, *variant["events"]]
        history = replay(w["initial"], seq)
        variant.update(events=seq, states=history, answers=answers(history, seq))
    return w


def prompts(seed):
    for w in worlds(seed):
        longer = handoff(w)
        for lang in ["en", "fr", "zh"]:
            for vis in [False, True]:

                def example(world, query="observer", lang=lang, vis=vis):
                    return render(world, lang, "explicit", query, vis)

                r = example(w)
                t = r["text"]
                s = r["spans"]
                a = t[s["observer"][0] : s["observer"][1]]
                sep = "" if lang == "zh" else " "
                intro = t[: s["mover"][0]]
                action = ACTION[lang] + t[s["mover"][0] : s["observer"][0]].strip()
                suffix = t[s["event_end"][1] :]
                for cue, phrases in [("room", ROOM), ("see", SEE)]:
                    statement = phrases[lang][vis].format(a=a)
                    for order, parts in [
                        ("before", [statement, action]),
                        ("after", [action, statement]),
                    ]:
                        yield changed(
                            r, cue + "_" + order, intro + sep.join(parts) + suffix
                        )
                r = example(w, "visibility")
                choices = "   ".join(
                    f"{c}: {OPTIONS[lang][r['code_to_index'][c]]}" for c in r["codes"]
                )
                yield changed(
                    r, "expanded", r["text"].rsplit("\n", 1)[0] + "\n" + choices
                )
                r = example(longer)
                yield changed(r, "handoff", r["text"])


def changed(r, condition, text):
    return {
        **r,
        "template": condition,
        "render_id": r["render_id"] + "-" + condition,
        "text": text,
        "spans": {},
        "prompt_checksum": sha256(text.encode()).hexdigest(),
    }


@torch.no_grad()
def run(model, tok, out, seed):
    rows = sorted(prompts(seed), key=lambda r: len(r["text"]))
    folder = out / "diagnostics"
    folder.mkdir(exist_ok=True)
    records = []
    for i in range(0, len(rows), 32):
        batch = rows[i : i + 32]
        path = folder / f"{i:05}.json"
        if not path.exists():
            encode(batch, tok, 512)
            logits = model(**inputs(batch, tok, model.device), logits_to_keep=1).logits[
                :, -1
            ]
            save(
                path,
                [
                    {k: v for k, v in {**r, **p}.items() if k != "ids"}
                    for r, p in zip(batch, score(batch, logits), strict=True)
                ],
            )
        saved = json.loads(path.read_text())
        if [(r["render_id"], r["prompt_checksum"]) for r in saved] != [
            (r["render_id"], r["prompt_checksum"]) for r in batch
        ]:
            raise ValueError("incompatible diagnostics")
        records.extend(saved)
    results = []
    for (condition, lang), x in pd.DataFrame(records).groupby(["template", "language"]):
        pairs = x.pivot(index="world_id", columns="visible", values="correct")
        if pairs.shape != (96, 2) or pairs.isna().any().any():
            raise ValueError("incomplete paired comparison")
        results.append(
            {
                "condition": condition,
                "language": lang,
                "both": int(pairs.all(axis=1).sum()),
                "unseen": int(pairs[False].sum()),
                "seen": int(pairs[True].sum()),
                "worlds": 96,
            }
        )
    atomic(out / "diagnostics.csv", pd.DataFrame(results).to_csv(index=False))
