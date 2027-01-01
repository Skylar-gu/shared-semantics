"""Apertus 15T localization using only the ordinary, unprompted mover question."""

import argparse
import hashlib
import json
import time
from itertools import product
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from experiments import apertus, apertus_clause, part2, proposal
from experiments import apertus_transfer as t
from shared_computation import cache
from shared_computation.cli import check_run, digest, preflight

BLOCKS = (5, 6, 7, 8, 9)
QUERIES = ("observer", "mover", "physical")
NEW = {"check": "Arthur Diane Xavier Lara", "check_donor": "Vincent Naomi Edgar Audrey"}
CONTROLS = ("same", "random", "reverse")


def panel(language, split):
    """Use the old original_mover text as the only mover query."""
    with patch.dict(t.CASTS, NEW):
        entries = list(t.panel(language, split))
    grouped = {}
    for r in entries:
        if r["query"] == "mover":
            continue
        if split.startswith("check"):
            r["world_id"] = r["world_id"].replace("simple-", "regular-")
            r["render_id"] = r["render_id"].replace("simple-", "regular-")
        r["prompt_role"] = r["query"]
        if r["query"] == "original_mover":
            r["query"] = "mover"
        grouped.setdefault((r["world_id"], r["visible"]), {})[r["query"]] = r
    queries = QUERIES[:1] if split.endswith("_donor") else QUERIES
    return [g[q] for g in grouped.values() for q in queries]


def prepare(tok):
    names = " ".join(NEW.values()).split()
    if len(set(names)) != 8 or set(names) & set(
        " ".join([*t.CASTS.values(), *proposal.NAMES.values()]).split()
    ):
        raise ValueError("Repeated identities")
    prior = {r["text"] for l, s in product(t.LANGS, t.CASTS) for r in t.panel(l, s)}
    panels = {l: {} for l in t.LANGS}
    for l, s in product(t.LANGS, ("select", "select_donor", "check", "check_donor")):
        rows = panel(l, s)
        if len({r["text"] for r in rows}) != (192 if s.endswith("_donor") else 576):
            raise ValueError("Duplicated episodes")
        if any((r["text"] in prior) != s.startswith("select") for r in rows):
            raise ValueError("Selection or fresh-cast mismatch")
        proposal.encode(tok, rows)
        tails = [
            tok(
                " " + cue + (" this move." if l == "en" else " ce déplacement."),
                add_special_tokens=False,
            ).input_ids
            for cue in proposal.CUES[l][0]
        ]
        for r, prefix in zip(
            rows, tok([r["story"] for r in rows]).input_ids, strict=True
        ):
            tail = tails[int(r["visible"])]
            if (
                len(tail) < 4
                or prefix[-len(tail) :] != tail
                or r["ids"][: len(prefix)] != prefix
            ):
                raise ValueError("Clause alignment failed")
            r["position"] = len(prefix) - len(r["ids"]) - 1
        panels[l][s] = rows
    panels["en"]["fit"] = apertus_clause.prepare(tok, "en")[0]
    return panels


def admissible(r):
    return bool(
        r["competent"]
        and min(r["add"], r["remove"]) > 0
        and r["wins"] >= 0.7 * r["eligible"]
        and min(r["mover_stable"], r["physical_stable"]) >= 0.9 * r["n"]
    )


def choose(grid):
    passing = [b for b in BLOCKS if all(admissible(grid[b, l]) for l in t.LANGS)]
    return max(
        passing,
        key=lambda b: (
            min(grid[b, l]["joint"] / grid[b, l]["eligible"] for l in t.LANGS),
            -b,
        ),
        default=None,
    )


def capture(net, tok, rows, blocks):
    with patch.object(part2, "LAYERS", list(blocks)):
        hidden, scores = apertus_clause.capture(net, tok, rows)
    return {b: hidden[:, j].contiguous() for j, b in enumerate(blocks)}, scores


def frozen_inputs(prior):
    manifest = json.loads((prior / "manifest.json").read_text())
    status = json.loads((prior / "status.json").read_text())
    if (
        not status["complete"]
        or status["manifest"] != digest(manifest)
        or manifest["block"] != 7
        or manifest["revision"] != apertus.REV
    ):
        raise ValueError("Incompatible reference")
    return {
        name: hashlib.sha256((prior / name).read_bytes()).hexdigest()
        for name in (
            "manifest.json",
            "coordinates.pt",
            "select-donors.pt",
            "select-en-donors.parquet",
            "select-fr-donors.parquet",
        )
    }


def check_replay(prior, axis, projections, out):
    expected = torch.load(
        prior / "coordinates.pt", map_location="cpu", weights_only=True
    )
    torch.testing.assert_close(axis.cpu(), expected["axes"]["en"])
    prev = torch.load(prior / "select-donors.pt", map_location="cpu", weights_only=True)
    for l in t.LANGS:
        torch.testing.assert_close(
            projections[l, 7].cpu(), prev[l]["en"], rtol=1e-5, atol=1e-4
        )
        file = f"select-{l}-donors.parquet"
        old, new = (pd.read_parquet(p / file) for p in (prior, out))
        for field in ("prompt_checksum", "render_id", "gold", "margin", "logits"):
            np.testing.assert_array_equal(np.stack(old[field]), np.stack(new[field]))


def donors_for(net, tok, panels, axes, blocks, split, out):
    valid = np.ones(96, dtype=bool)
    values = {}
    for l in t.LANGS:
        rows = panels[l][split + "_donor"]
        states, scores = capture(net, tok, rows, blocks)
        valid &= np.array([r["margin"] > 0 for r in scores]).reshape(96, 2).all(1)
        t.save_frame(
            pd.DataFrame([{**r, **p} for r, p in zip(rows, scores, strict=True)]),
            out / f"{split}-{l}-donors.parquet",
        )
        for b in blocks:
            values[l, b] = t.project(states[b], axes[b])
    cache.atomic(out / f"{split}-donors.pt", {k: v.cpu() for k, v in values.items()})
    return values, valid


def run(net, tok, panels, out, prior):
    h, _ = capture(net, tok, panels["en"]["fit"], BLOCKS)
    axes = {b: F.normalize((x[1::2] - x[::2]).mean(0), dim=-1) for b, x in h.items()}
    del h
    cache.atomic(out / "axes.pt", {b: x.cpu() for b, x in axes.items()})
    table = []
    results = {}
    counts = {}
    values = {}
    valid = {}
    base = {}

    def write():
        cache.atomic(out / "qualification.csv", pd.DataFrame(table).to_csv(index=False))

    def evaluate(split, src, tgt, block, arm):
        key = split, src, tgt, block
        with patch.object(t, "BLOCK", block):
            frame = t.forward(
                net,
                tok,
                panels[tgt][split],
                axes[block],
                values[split][src, block],
                arm,
            )
        if arm == "clean":
            base[split, tgt] = frame
        # The assessor uses the module query list only to enumerate stability rates.
        with patch.object(t, "QUERIES", QUERIES):
            r, trial = t.assess(base[split, tgt], frame, valid[split])
        r.update(
            split=split,
            source=src,
            target=tgt,
            basis="native",
            age="15000",
            block=block,
            arm=arm,
            donors=int(valid[split].sum()),
        )
        if arm == "swap":
            r.update(t.intervals({"swap": trial}))
            r["point_screen"] = admissible(r)
            print(
                split,
                src,
                tgt,
                block,
                r["wins"],
                r["eligible"],
                r["mover_stable"],
                r["joint"],
                r["point_screen"],
                flush=True,
            )
        results.setdefault(key, {})[arm] = r
        counts.setdefault(key, {})[arm] = trial
        table.append(r)
        t.save_frame(frame, out / f"{split}-{src}-{tgt}-{block}-{arm}.parquet")
        write()
        return r

    def certify(split, src, tgt, block):
        key = split, src, tgt, block
        if "swap" not in results.get(key, {}):
            evaluate(*key, "swap")
        for a in CONTROLS:
            evaluate(*key, a)
        reference = None if src == tgt else counts[split, tgt, tgt, block]["swap"]
        r = results[key]["swap"]
        r.update(t.intervals(counts[key], reference))
        r["pass_screen"] = t.passes(results[key]) and (
            src == tgt or r["gap_upper"] <= 0.10
        )
        write()
        return r["pass_screen"]

    selected = None
    for split in ("select", "check"):
        blocks = BLOCKS if split == "select" else (selected,)
        values[split], valid[split] = donors_for(
            net, tok, panels, axes, blocks, split, out
        )
        if split == "select":
            check_replay(prior, axes[7], values[split], out)
        clean_block = 7 if split == "select" else selected
        behavior = [
            evaluate(split, l, l, clean_block, "clean")["competent"] for l in t.LANGS
        ]
        if not all(behavior):
            return selected, split + " behavior failed"
        if split == "select":
            grid = {
                (b, l): evaluate(split, l, l, b, "swap")
                for b, l in product(BLOCKS, t.LANGS)
            }
            selected = choose(grid)
            cache.save(
                out / "selection.json",
                {
                    "block": selected,
                    "rule": "maximize worst eligible joint rate then shallower among bilingual point passes",
                },
            )
            if selected is None:
                return None, "no joint local point pass"
        local = [certify(split, l, l, selected) for l in t.LANGS]
        if not all(local):
            return selected, split + " local controls failed"
    for split in ("select", "check"):
        for src, tgt in (t.LANGS, t.LANGS[::-1]):
            certify(split, src, tgt, selected)
    return selected, "transfer evaluated"


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prior", type=Path, default=Path("runs/transfer-15000"))
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    path, rev, tok = t.snapshot("15000", not args.validate)
    panels = prepare(tok)
    manifest = {
        "age": "15000",
        "revision": rev,
        "blocks": list(BLOCKS),
        "gain": 1,
        "rank_per_token": 1,
        "basis": "en",
        "seed": 31,
        "prior": frozen_inputs(args.prior),
        "panel_hash": digest(panels),
        "sources": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__),
                Path(t.__file__),
                Path(proposal.__file__),
                Path(apertus_clause.__file__),
            )
        },
    }
    print(manifest["panel_hash"], flush=True)
    if args.validate:
        return
    check_run(args.out, manifest, False)
    # Recheck after hashing the snapshot. Another job may have started.
    while torch.cuda.mem_get_info()[0] < 23 * 1024**3:
        time.sleep(5)
    preflight(args.out)
    cache.save(args.out / "panels.json", panels)
    begin = perf_counter()
    net = (
        AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="sdpa",
        )
        .eval()
        .requires_grad_(False)
    )
    selected, reason = run(net, tok, panels, args.out, args.prior)
    cache.save(
        args.out / "status.json",
        {
            "manifest": digest(manifest),
            "complete": True,
            "passed": None,
            "purpose": "exploratory unmarked mover localization",
            "selected": selected,
            "reason": reason,
            "seconds": perf_counter() - begin,
            "peak": torch.cuda.max_memory_allocated(),
        },
    )
    print(selected, reason, flush=True)


if __name__ == "__main__":
    main()
