"""Exploratory monolingual full-rank contrasts at a pre-question site."""

import json
from contextlib import ExitStack

import torch

from .cache import capture, save
from .evaluate import metrics
from .generate import donors
from .model import inputs, positions
from .patch import at_positions, random_shift
from .score import score
from .smoke import panel


def align(batch):
    widths = set()
    for r in batch:
        p = r["positions"]
        widths.add(p["event_end"] - p["visibility"] + 1)
    if len(widths) != 1 or min(widths) < 2:
        raise ValueError("Unaligned clause endings")
    sites = [f"clause_{i}" for i in range(widths.pop())]
    for r in batch:
        for i, site in enumerate(sites):
            r["positions"][site] = r["positions"]["visibility"] + i
    return sites


@torch.no_grad()
def run(model, tok, rows, out, seed, language="en", development=None):
    if development is None:
        matches = donors(seed)
        ids = list(matches)[64:]
    else:
        matches = development
        ids = list(matches)
    keys = panel(ids, ["observer", "physical", "mover", "unrelated"])
    data = {
        (r["world_id"], r["visible"], r["query"]): r
        for r in rows
        if r["language"] == language and r["template"] == "explicit"
    }
    sites = align([data[k] for k in keys])
    clean = {}
    cache = {}
    for i in range(0, len(keys), 32):
        chunk = keys[i : i + 32]
        batch = [data[k] for k in chunk]
        with capture(model, batch, [20], sites) as values:
            logits = model(**inputs(batch, tok, model.device), logits_to_keep=1).logits[
                :, -1
            ]
        clean.update(zip(chunk, score(batch, logits), strict=True))
        for k, v in zip(chunk, values[0], strict=True):
            if k[2] == "observer":
                cache[k[:2]] = v.float()
    names = ["identity", "end", "end_random", "clause", "clause_random", "reverse"]
    if development is not None:
        names = ["identity", "clause", "clause_random", "reverse"]
    results = {name: [] for name in names}
    folder = out / "contrasts"
    folder.mkdir(exist_ok=True)
    for i in range(0, len(keys), 32):
        chunk = keys[i : i + 32]
        batch = [data[k] for k in chunk]
        # All questions share identical pre-query positions within each world.
        delta = torch.stack(
            [cache[matches[w], not v] - cache[matches[w], v] for w, v, _ in chunk]
        )
        generator = torch.Generator(device=model.device).manual_seed(seed + i)
        # Reuse the same norm-matched noise for all four questions per edit.
        noise = random_shift(delta[::4], generator).repeat_interleave(4, dim=0)
        for name in names:
            path = folder / f"{name}_{i}.json"
            if path.exists():
                results[name].extend(json.loads(path.read_text()))
                continue
            shift = noise if name.endswith("_random") else delta.clone()
            if name.startswith("end"):
                shift = shift.clone()
                shift[:, :-1] = 0
            elif name == "identity":
                shift.zero_()
            elif name == "reverse":
                shift.neg_()
            with ExitStack() as stack:
                for j, site in enumerate(sites):

                    def change(h, dx=shift[:, j]):
                        return (h.float() + dx).to(h.dtype)

                    stack.enter_context(
                        at_positions(
                            model.model.layers[20], positions(batch, site), change
                        )
                    )
                logits = model(
                    **inputs(batch, tok, model.device), logits_to_keep=1
                ).logits[:, -1]
            records = []
            for key, p, norm in zip(
                chunk,
                score(batch, logits),
                shift.flatten(1).norm(dim=1).tolist(),
                strict=True,
            ):
                w, v, q = key
                r = data[key]
                d = matches[w]
                cf = data[w, not v, q]["gold"]
                before = clean[key]
                j = r["codes"].index(cf)
                k = r["codes"].index(r["gold"])
                after = p["logits"]
                base = before["logits"]
                records.append(
                    {
                        **p,
                        "world_id": w,
                        "donor": d,
                        "render_id": r["render_id"],
                        "query": q,
                        "visible": v,
                        "gold": r["gold"],
                        "cf_gold": cf,
                        "patch_norm": norm,
                        "clean": before["pred"],
                        "clean_logits": base,
                        "clean_probabilities": before["probabilities"],
                        "margin_shift": after[j] - after[k] - base[j] + base[k],
                        "donor_ok": all(
                            clean[d, b, "observer"]["correct"] for b in (True, False)
                        ),
                    }
                )
            save(path, records)
            results[name].extend(records)
    summary = {}
    for name, records in results.items():
        if len({r["render_id"] for r in records}) != len(keys):
            raise ValueError("Incomplete contrast run")
        summary[name] = {
            "all": metrics(records),
            "seen": metrics([r for r in records if r["visible"]]),
            "unseen": metrics([r for r in records if not r["visible"]]),
        }
    save(out / "contrasts.json", summary)
    return summary


def development_panel(seed):
    from .render import render
    from .splits import build_split, visibility_pairs

    worlds = [
        w for w in build_split(seed, "dev") if len(w["variants"]["0"]["events"]) == 1
    ]
    for w in worlds:
        w["codes"] = list("GHI" if w["codes"][0] == "A" else "JKL")
    matches = {
        p["recipient_world"]: p["donor_world"]
        for p in visibility_pairs(worlds, "en", "en")
    }
    rows = [
        render(w, language, "explicit", q, v)
        for w in worlds
        for language in ("en", "fr", "zh")
        for v in (False, True)
        for q in ("observer", "physical", "mover", "unrelated")
    ]
    return worlds, matches, rows


def validate(model, tok, out, seed, limit):
    from .score import encode

    worlds, matches, rows = development_panel(seed)
    save(out / "dev_worlds.json", worlds)
    for i in range(0, len(rows), 128):
        encode(rows[i : i + 128], tok, limit)
    save(out / "dev_prompts.json", rows)
    summary = {}
    for lang in ("en", "fr", "zh"):
        folder = out / lang
        folder.mkdir(exist_ok=True)
        result = run(model, tok, rows, folder, seed, lang, matches)
        controls = [
            r
            for file in sorted((folder / "contrasts").glob("identity_*.json"))
            for r in json.loads(file.read_text())
        ]
        by_query = {}
        for q in ("observer", "physical", "mover", "unrelated"):
            subset = [r for r in controls if r["query"] == q]
            correct = [
                {
                    r["world_id"]
                    for r in subset
                    if r["visible"] == v and r["clean"] == r["gold"]
                }
                for v in (False, True)
            ]
            by_query[q] = {
                "both": len(correct[0] & correct[1]),
                "seen": len(correct[1]),
                "unseen": len(correct[0]),
            }
        summary[lang] = {"clean": by_query, "n": len(worlds), "metrics": result}
        print(lang, by_query, result["clause"]["all"], flush=True)
    save(out / "within.json", summary)
