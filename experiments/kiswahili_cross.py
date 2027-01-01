"""Cross the language of the story and of the question/options on the pilot."""

import json
from hashlib import sha256
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml
from calibration import options, start

from shared_computation import african, model, render
from shared_computation.cache import save
from shared_computation.cli import digest
from shared_computation.generate import worlds
from shared_computation.language_screen import behavior

REMINDER = "\nAnswer with one option letter only."


def stitch(rows, story, question):
    a = rows[story]
    b = rows[question]
    if any(
        a[k] != b[k]
        for k in [
            "gold",
            "world_id",
            "visible",
            "query",
            "choice_order",
            "code_to_index",
        ]
    ):
        raise ValueError("Unmatched world or code")
    left = a["spans"]["event_end"][1]
    right = b["spans"]["event_end"][1]
    text = a["text"][:left] + b["text"][right:] + REMINDER
    spans = {k: v for k, v in a["spans"].items() if not k.startswith("query.")}
    spans.update(
        {
            k: [i + left - right, j + left - right]
            for k, (i, j) in b["spans"].items()
            if k.startswith("query.")
        }
    )
    return {
        **a,
        "language": story,
        "query_language": question,
        "template": story + "-" + question,
        "render_id": a["render_id"] + "-question-" + question,
        "text": text,
        "spans": spans,
        "prompt_checksum": sha256(text.encode()).hexdigest(),
    }


def panels(seed=30):
    records = []
    with patch.dict(render.NAMES, {"en": " ".join(african.NAMES["sw"])}):
        for w, q, v in product(worlds(seed), african.QUERIES, (False, True)):
            rows = {
                "sw": african.render(w, "sw", q, v),
                "en": render.render(w, "en", "explicit", q, v),
            }
            for context, question in product(rows, repeat=2):
                records.append(stitch(rows, context, question))
    return records


def paired(rows):
    df = pd.DataFrame(rows)
    out = {}
    for query, g in df.groupby("query"):
        wide = g.pivot(
            index=["template", "world_id"], columns="visible", values="correct"
        )
        if wide.shape != (384, 2) or wide.isna().any().any():
            raise ValueError("Incomplete panel")
        pairs = wide.all(axis=1).unstack("template")
        out[query] = {}
        for before, after in [
            ("sw-sw", "sw-en"),
            ("sw-sw", "en-sw"),
            ("en-en", "en-sw"),
            ("en-en", "sw-en"),
        ]:
            delta = pairs[after].astype(int) - pairs[before].astype(int)
            draws = (
                np.random.default_rng(30).choice(delta, (5000, len(delta))).mean(axis=1)
            )
            out[query][before + " to " + after] = {
                "n": len(pairs),
                "gain": int((delta > 0).sum()),
                "loss": int((delta < 0).sum()),
                "delta": float(delta.mean()),
                "ci": np.quantile(draws, [0.025, 0.975]).tolist(),
            }
    return out


if __name__ == "__main__":
    args = options().parse_args()
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    panel = panels()
    status = start(
        args,
        cfg,
        [Path(__file__), Path(__file__).with_name("calibration.py")],
        {"rows": digest(panel)},
    )
    tok = model.tokenizer(cfg)
    net = model.load(cfg)
    status["results"]["cross"] = behavior(net, tok, panel, "cross", args.out)
    data = [
        r
        for p in (args.out / "cross").glob("*.json")
        for r in json.loads(p.read_text())
    ]
    save(args.out / "effects.json", paired(data))
    save(args.out / "status.json", status)
