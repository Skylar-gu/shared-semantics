"""Recount a controlled color vocabulary correction from raw Qwen logits."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def read(folder):
    table = {}
    for path in sorted(folder.glob("??-*.json")):
        for r in json.loads(path.read_text()):
            key = r["language"], r["form"], r["positive"], r["world_id"], r["visible"]
            if key in table:
                raise ValueError("Duplicated polarity trial")
            j = r["codes"].index(r["gold"])
            logits = np.asarray(r["logits"])
            if logits.shape != (3,) or not np.isfinite(logits).all():
                raise ValueError("Bad candidate scores")
            margin = logits[j] - np.delete(logits, j).max()
            if r["margin"] != margin or r["codes"][logits.argmax()] != r["pred"]:
                raise ValueError("Inconsistent logits")
            table[key] = r
    if len(table) != 2352:
        raise ValueError("Incomplete panel")
    return table


def compare(first, second):
    if set(first) != set(second):
        raise ValueError("Different histories")
    for key, r in first.items():
        new = second[key]
        if any(new[k] != r[k] for k in ("codes", "gold", "render_id")):
            raise ValueError("Changed task or answer")
        text = r["text"]
        if key[0] == "fr":
            for old, label in [
                ("lavande", "écarlate"),
                ("marine", "lavande"),
                ("bleu", "bleu marine"),
            ]:
                text = text.replace("la boîte " + old, "la boîte " + label)
        if text != new["text"]:
            raise ValueError("Unexpected change outside the versioned palette")


def score(table, vector, version):
    for lang, form, positive in dict.fromkeys(k[:3] for k in table):
        rows = {k[3:]: v for k, v in table.items() if k[:3] == (lang, form, positive)}
        ids = sorted({w for w, _ in rows})
        if len(ids) != 56 or set(rows) != set(product(ids, (False, True))):
            raise ValueError("Missing opposite visibility")
        pairs = [(rows[w, False], rows[w, True]) for w in ids]
        if not all(a["gold"] != b["gold"] for a, b in pairs):
            raise ValueError("Missing answer change")
        shift = np.stack([np.subtract(b["z"], a["z"]) for a, b in pairs])
        proj = shift @ vector / (vector @ vector)
        yield {
            "version": version,
            "language": lang,
            "form": form,
            "preference": positive,
            "changed_pairs": len(pairs),
            "strict_pairs": sum(a["margin"] > 0 and b["margin"] > 0 for a, b in pairs),
            "ties": sum(r["margin"] == 0 for r in rows.values()),
            "positive": int((proj > 0).sum()),
            "mean_projection": float(proj.mean()),
            **{f"site{i}_positive": int(n) for i, n in enumerate((shift > 0).sum(0))},
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    first = read(Path("runs/polarity-v1"))
    second = read(Path("runs/polarity-corrected-v2"))
    compare(first, second)
    vector = torch.load(
        "runs/common-donor/coordinates.pt", weights_only=True, map_location="cpu"
    )["fixed"].numpy()
    result = pd.DataFrame([*score(first, vector, 1), *score(second, vector, 2)])
    print(result[result.form == "reversed"].to_string(index=False))
    result.to_csv(args.out, index=False, mode="x")
