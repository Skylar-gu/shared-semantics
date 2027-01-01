"""15T one-witness exploratory codebooks, frozen English axes and check donors."""

import argparse
import hashlib
import json
import time
from itertools import combinations, product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM

from experiments import apertus, proposal
from experiments import apertus_transfer as t
from shared_computation import cache
from shared_computation.cli import check_run, digest, preflight

CASTS = {"coded": "Elena Samuel Marion Evan", "direct": "Caroline Noah Adele Albert"}
BOOKS = ("AB", "CD", "EF", "GH", "MN", "PQ")
ARMS = ("swap", "same", "random", "reverse")
# Pin only the existing 15T development inputs used here.
PIN = {
    "manifest.json": "d9932002cc27ef8a75616c6e3967f549bbb4cdaf25dad34c35d351d1a13a9ec5",
    "coordinates.pt": "72057491a46478195f060d34907b09d90d9c400edcbeda079897252b18fc5a7c",
    "check-donors.pt": "e7b859de864569518732bf0eeb52df9398c6f2a5c884aa668a6716b6cd4e9a4a",
    "check-en-donors.parquet": "27aff057d4d933642a6915cda73d95287a750d7adb188137d32936386ff81341",
    "check-fr-donors.parquet": "8a4958784e3c6a0401709998d44e4645001c5ee3e27662e9d897a1853c7dae21",
}


def assignments():
    """Random balanced assignment, rejecting collisions in the direct stories."""
    rng = np.random.default_rng([31, 1])
    choices = list(product(BOOKS, range(2), range(2)))
    for _ in range(10000):
        strata = {
            (m, d): iter([choices[i] for i in rng.permutation(24)])
            for m, d in product(range(2), repeat=2)
        }
        sequence = [
            next(strata[m, d]) for _, m, d in product(range(24), range(2), range(2))
        ]
        if all(
            a[0] != b[0] or a[1] == b[1]
            for a, b in zip(sequence[::2], sequence[1::2], strict=True)
        ):
            return sequence
    raise ValueError("No unique balanced panel")


def panel(language, condition):
    design = assignments()
    donor_ids = np.random.default_rng(31).permutation(96)
    names = CASTS[condition].split()
    for i, ((left, right), obj, m, dst) in enumerate(
        product(combinations(names, 2), range(4), range(2), range(2))
    ):
        x, y = (left, right) if (i // 4 + i // 16) % 2 else (right, left)
        a, b = (left, right) if m else (right, left)
        item = proposal.OBJECTS[language][obj]
        book, flip, first = design[i]
        codes = [" " + book[k ^ flip] for k in range(2)]
        if language == "en":
            boxes = ["the red box", "the white box"]
            labels = ["box" + c for c in codes]
            declarations = [
                f"{box} is {name}" for box, name in zip(boxes, labels, strict=True)
            ]
            header = declarations[first] + " and " + declarations[1 - first] + ". "
            stem = f" thinks {item} is in box"
            prompts = [
                f" {a}" + stem,
                f" {b}, who moved {item}," + stem,
                f" {item.capitalize()} is now in box",
                f" {b}" + stem,
            ]
        else:
            boxes = ["la boîte rouge", "la boîte blanche"]
            labels = ["la boîte" + c for c in codes]
            declarations = [
                f"{box} est {name}" for box, name in zip(boxes, labels, strict=True)
            ]
            header = declarations[first] + " et " + declarations[1 - first] + ". "
            stem = f" pense que {item} est dans la boîte"
            prompts = [
                f" {a}" + stem,
                f" {b}, qui a déplacé {item}," + stem,
                f" {item.capitalize()} est maintenant dans la boîte",
                f" {b}" + stem,
            ]
        # Capitalize just the sentence initial, preserving both uppercase labels.
        header = header[0].upper() + header[1:]
        if condition == "direct":
            boxes = labels
            header = ""
        old, new = boxes[1 - dst], boxes[dst]
        for seen in [False, True]:
            cue = proposal.CUES[language][0][int(seen)]
            if language == "en":
                story = (
                    header
                    + f"{x} and {y} both know that {item} is in {old}. {b} moves {item} to {new}. {a} {cue} this move."
                )
            else:
                story = (
                    header
                    + f"{x} et {y} savent que {item} est dans {old}. {b} déplace {item} dans {new}. {a} {cue} ce déplacement."
                )
            wid = f"letter-{condition}-{i:03d}"
            for q, prompt in zip(t.QUERIES, prompts, strict=True):
                text = story + prompt
                yield {
                    "world_id": wid,
                    "split": condition,
                    "language": language,
                    "visible": seen,
                    "idx": int(donor_ids[i]),
                    "physical": dst,
                    "story": story,
                    "text": text,
                    "query": q,
                    "codes": codes,
                    "book": book,
                    "flip": flip,
                    "first": first if condition == "coded" else None,
                    "mover": m,
                    "object": obj,
                    "gold": codes[1 - dst if not seen and q == "observer" else dst],
                    "render_id": f"{wid}-{language}-{int(seen)}-{q}",
                    "prompt_checksum": hashlib.sha256(text.encode()).hexdigest(),
                }


def prepare(tok):
    old_names = set(
        " ".join([*t.CASTS.values(), *proposal.NAMES.values(), "Iris Omar"]).split()
    )
    names = " ".join(CASTS.values()).split()
    if old_names.intersection(names) or len(set(names)) != 8:
        raise ValueError("Reused names")
    panels = {k: {} for k in CASTS}
    prior = {r["text"] for s, l in product(t.CASTS, t.LANGS) for r in t.panel(l, s)}
    for condition, l in product(CASTS, t.LANGS):
        rows = list(panel(l, condition))
        if len({r["text"] for r in rows}) != 768 or any(
            r["text"] in prior for r in rows
        ):
            raise ValueError("Repeated prompt")
        prior.update(r["text"] for r in rows)
        proposal.encode(tok, rows)
        tails = [
            tok(
                " " + cue + (" this move." if l == "en" else " ce déplacement."),
                add_special_tokens=False,
            ).input_ids
            for cue in proposal.CUES[l][0]
        ]
        prefixes = tok([r["story"] for r in rows[::4]]).input_ids
        for i, r in enumerate(rows):
            prefix = prefixes[i // 4]
            tail = tails[int(r["visible"])]
            if (
                len(tail) < 4
                or prefix[-len(tail) :] != tail
                or r["ids"][: len(prefix)] != prefix
            ):
                raise ValueError("Unaligned observation clause")
            r["position"] = len(prefix) - len(r["ids"]) - 1
        panels[condition][l] = rows
    return panels


def read_frozen(root):
    for name, expected in PIN.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unverified 15T input {name}")
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["block"] != t.BLOCK or manifest["revision"] != apertus.REV:
        raise ValueError("Unmatched age or block")
    axis = torch.load(root / "coordinates.pt", map_location="cpu", weights_only=True)[
        "axes"
    ]["en"]
    torch.testing.assert_close(axis.norm(dim=1), torch.ones(4))
    projections = torch.load(
        root / "check-donors.pt", map_location="cpu", weights_only=True
    )
    valid = np.ones(96, dtype=bool)
    donors = {}
    for lang in t.LANGS:
        frame = pd.read_parquet(root / f"check-{lang}-donors.parquet")
        expected = list(t.panel(lang, "check_donor"))
        for r, v in zip(expected, frame.to_dict("records"), strict=True):
            if any(
                r[k] != v[k]
                for k in (
                    "world_id",
                    "render_id",
                    "gold",
                    "prompt_checksum",
                    "visible",
                    "text",
                )
            ) or r["codes"] != list(v["codes"]):
                raise ValueError("Mismatch in donor projections and score ordering")
        margins = np.array(
            [
                v[code.index(gold)] - v[1 - code.index(gold)]
                for v, code, gold in zip(
                    frame.logits, frame.codes.map(list), frame.gold, strict=True
                )
            ]
        )
        np.testing.assert_allclose(frame.margin, margins)
        valid &= (margins > 0).reshape(96, 2).all(axis=1)
        donors[lang] = projections[lang]["en"]
        if donors[lang].shape != (192, 4) or not torch.isfinite(donors[lang]).all():
            raise ValueError("Invalid donor coordinates")
    return axis, donors, valid


def run(net, tok, panels, axis, donors, valid, out):
    all_rows = []

    def record(condition, src, tgt, arm, clean=None):
        frame = t.forward(net, tok, panels[condition][tgt], axis, donors[src], arm)
        report, trial = t.assess(frame if clean is None else clean, frame, valid)
        report.update(
            split=condition,
            source=src,
            target=tgt,
            age="15000",
            basis="native",
            arm=arm,
            donors=int(valid.sum()),
            observer_ties=int((t.wide(frame, "margin").observer == 0).sum()),
            unmarked_correct=int((t.wide(frame, "margin").original_mover > 0).sum()),
        )
        all_rows.append(report)
        t.save_frame(frame, out / f"{condition}-{src}-{tgt}-{arm}.parquet")
        return frame, report, trial

    def write():
        cache.atomic(
            out / "qualification.csv", pd.DataFrame(all_rows).to_csv(index=False)
        )

    for condition in CASTS:
        base = {}
        competent = []
        for l in t.LANGS:
            frame, report, _ = record(condition, l, l, "clean")
            base[l] = frame
            competent.append(report["competent"])
            print(
                condition,
                l,
                report["observer"],
                report["physical_correct"],
                report["paired"],
                report["competent"],
                flush=True,
            )
        write()
        if not all(competent):
            continue
        local = {}
        for src, tgt in [("en", "en"), ("fr", "fr"), t.LANGS, t.LANGS[::-1]]:
            if src != tgt and not all(local[l][0] for l in t.LANGS):
                break
            trials = {}
            rows = {}
            for arm in ARMS:
                _, rows[arm], trials[arm] = record(condition, src, tgt, arm, base[tgt])
            r = rows["swap"]
            r.update(t.intervals(trials, None if src == tgt else local[tgt][1]))
            r["pass_screen"] = t.passes(rows) and (src == tgt or r["gap_upper"] <= 0.10)
            if src == tgt:
                local[tgt] = (r["pass_screen"], trials["swap"])
            write()
            print(
                condition,
                src,
                tgt,
                r["wins"],
                r["eligible"],
                r["pass_screen"],
                flush=True,
            )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prior", type=Path, default=Path("runs/transfer-15000"))
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    path, rev, tok = t.snapshot("15000", not args.validate)
    panels = prepare(tok)
    axis, donors, valid = read_frozen(args.prior)
    manifest = {
        "age": "15000",
        "revision": rev,
        "block": t.BLOCK,
        "gain": 1,
        "seed": 31,
        "panel_hash": digest(panels),
        "frozen": PIN,
        "valid_donors": np.flatnonzero(valid).tolist(),
        "sources": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__),
                Path(t.__file__),
                Path(proposal.__file__),
                Path(t.apertus_clause.__file__),
            )
        },
    }
    print(manifest["panel_hash"], valid.sum(), flush=True)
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
    run(
        net,
        tok,
        panels,
        axis.to(net.device),
        {k: v.to(net.device) for k, v in donors.items()},
        valid,
        args.out,
    )
    cache.save(
        args.out / "status.json",
        {
            "manifest": digest(manifest),
            "complete": True,
            "passed": None,
            "purpose": "exploratory one-witness code screen",
            "seconds": perf_counter() - begin,
            "peak": torch.cuda.max_memory_allocated(),
        },
    )


if __name__ == "__main__":
    main()
