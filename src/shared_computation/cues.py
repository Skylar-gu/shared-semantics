"""Factorial development controls for the two-event binding task."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import pandas as pd
import torch
import yaml

from . import model
from .binding import _adapt, _row
from .cache import atomic, save
from .cli import check_run, digest, preflight
from .pilot import clock, profile
from .score import encode, score
from .splits import build_split

HINT = {
    "en": "For each object, use the last location the person saw it in. If the person missed its move, use its starting location.",
    "fr": "Pour chaque objet, retiens le dernier endroit où la personne l’a vu. Si elle n’a pas vu son déplacement, retiens sa position initiale.",
    "zh": "对每件物品，以这个人最后一次看到它时的位置为准。如果这个人没看到它被移动，就用它最初的位置。",
}
LINK = {"en": " the movement of {}", "fr": " le déplacement de {}", "zh": "{}被移动"}


def wording(r, named, hint):
    # All modified phrases are in gaps between semantic spans.
    text = r["text"]
    lang = r["language"]
    spans = r["spans"].copy()
    if named:
        for index in (2, 1):
            prefix = f"event{index}."
            a, b = spans[prefix + "object"]
            start = spans[prefix + "visibility"][1]
            end = spans[prefix + "event_end"][0]
            replacement = LINK[lang].format(text[a:b])
            shift = len(replacement) - (end - start)
            text = text[:start] + replacement + text[end:]
            spans = {
                k: [i + shift, j + shift] if i >= end else [i, j]
                for k, (i, j) in spans.items()
            }
            offset = start + replacement.index(text[a:b])
            spans[prefix + "cue_item"] = [offset, offset + (b - a)]
    if hint:
        pre = HINT[lang] + "\n"
        text = pre + text
        spans = {k: [i + len(pre), j + len(pre)] for k, (i, j) in spans.items()}
    return {
        **r,
        "text": text,
        "spans": spans,
        "named": named,
        "hint": hint,
        "prompt_checksum": hashlib.sha256(text.encode()).hexdigest(),
    }


def generate(seed):
    for w in build_split(seed, "dev"):
        if len(w["variants"]["0"]["events"]) != 2:
            continue
        for t, other in itertools.product((1, 2), (False, True)):
            history = _adapt(w, t, not other if t == 1 else other)
            for lang, v in itertools.product(("en", "fr", "zh"), (False, True)):
                r = _row(history, lang, v, "observer")
                for named, hint in itertools.product((False, True), repeat=2):
                    x = wording(r, named, hint)
                    x.update(
                        other_visible=other,
                        render_id=f"{r['render_id']}-{int(other)}-{int(named)}-{int(hint)}",
                    )
                    yield x


def summarize(rows):
    frame = pd.DataFrame(rows)
    if not frame.render_id.is_unique or len(rows) != 4608:
        raise ValueError(
            "Expected 48 worlds × 2 events × 4 histories × 3 languages × 4 conditions"
        )
    results = []
    for (lang, t, named, hint), g in frame.groupby(
        ["language", "event_index", "named", "hint"]
    ):
        pairs = g.pivot(
            index=["base_world_id", "other_visible"],
            columns="visible",
            values="correct",
        )
        pred = g.pivot(
            index=["base_world_id", "visible"], columns="other_visible", values="pred"
        )
        if (
            pairs.shape != (96, 2)
            or pairs.isna().any().any()
            or pred.isna().any().any()
        ):
            raise ValueError("Incomplete pairs")
        results.append(
            {
                "language": lang,
                "event": t,
                "named": named,
                "hint": hint,
                "pairs": len(pairs),
                "both": int(pairs.all(axis=1).sum()),
                "seen": int(pairs[True].sum()),
                "unseen": int(pairs[False].sum()),
                "other_flips": int((pred[True] != pred[False]).sum()),
            }
        )
    return pd.DataFrame(results)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--seed", type=int, default=30)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    a = parser.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    rows = list(generate(a.seed))
    out = a.out
    manifest = {
        "config": cfg,
        "model": model.source(cfg),
        "seed": a.seed,
        "rows": digest(rows),
        "source": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.glob("*.py")
        },
    }
    check_run(out, manifest, a.resume)
    if not (out / "environment.json").exists():
        preflight(out)
    tok = model.tokenizer(cfg)
    for i in range(0, len(rows), 128):
        encode(rows[i : i + 128], tok, cfg["max_tokens"])
    rows.sort(key=lambda r: r["tokens"])
    folder = out / "shards"
    folder.mkdir(exist_ok=True)
    net = model.load(cfg)
    torch.cuda.reset_peak_memory_stats()
    start = clock()
    records = []
    n_tokens = 0
    batch_size = cfg["batch"]
    for i in range(0, len(rows), batch_size):
        path = folder / f"{i:05}.json"
        batch = rows[i : i + batch_size]
        if not path.exists():
            logits = net(
                **model.inputs(batch, tok, net.device), logits_to_keep=1
            ).logits[:, -1]
            save(
                path,
                [{**r, **s} for r, s in zip(batch, score(batch, logits), strict=True)],
            )
            n_tokens += sum(r["tokens"] for r in batch)
        saved = json.loads(path.read_text())
        if [r["render_id"] for r in saved] != [r["render_id"] for r in batch]:
            raise ValueError("Mismatched shard")
        records.extend(saved)
    table = summarize(records)
    atomic(out / "summary.csv", table.to_csv(index=False))
    if not (out / "status.json").exists():
        save(
            out / "status.json",
            {
                "manifest": digest(manifest),
                "n": len(records),
                "path": "summary.csv",
                "passed": None,
                "reason": "Development cue diagnostic only",
                "new_tokens": n_tokens,
                "profile": profile(start, n_tokens),
            },
        )
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
