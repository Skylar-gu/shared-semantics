"""Frozen block-20 donor comparison on independently varied stories in each recipient language."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import pandas as pd
import qwen_holdout as base
import torch
import yaml

from shared_computation import model
from shared_computation import translated_binding as design
from shared_computation.cache import save
from shared_computation.cli import check_run, digest, preflight
from shared_computation.score import encode, score
from shared_computation.selective import LAYER, Assay

PARENT = Path("runs/qwen-holdout-a100-v1")
ARMS = ("clean", "en", "fr", "zh", "fixed", "same", "random")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def validate(tok, panel, lang):
    worlds, links, rows = panel
    if len(worlds) != len(links) or len(links) != 768 or len(rows) != 3072:
        raise ValueError("Wrong linked panel")
    for start in range(0, len(rows), 128):
        encode(rows[start : start + 128], tok, 512)
    sites = base.align(rows)
    base.verify_sites(
        SimpleNamespace(sites=sites, data=dict(enumerate(rows))), tok, lang
    )
    original = json.loads((PARENT / f"recipient-{lang}-panel.json").read_text())
    checks = {
        r["prompt_checksum"]
        for r in original[2]
        if int(r["world_id"][-3:]) >= 48 and r["query"] in design.QUERIES
    }
    found = set()
    prefixes = {}
    for row in rows:
        base.verify_chat(tok, row)
        prefix = row["ids"][: row["positions"]["event_end"] + 1]
        if prefixes.setdefault((row["world_id"], row["visible"]), prefix) != prefix:
            raise ValueError("Unequal prefix")
        found.add(row["prompt_checksum"])
    if len(found) != len(rows) or not checks <= found or len(checks) != 192:
        raise ValueError("Missing or repeated prompts")
    print(
        "Validated",
        len(found),
        "prompts including",
        len(checks),
        "originals",
        flush=True,
    )


def edit(task, axes, pairs, arm, seed, lang):
    receiver = torch.stack([task.vectors[k] for k in pairs])
    src = arm if arm in base.LANGS else lang
    line = axes["lines"]
    fixed = torch.stack([-axes["fixed"] if v else axes["fixed"] for _, v in pairs])
    values = torch.stack(
        [
            axes["projected"]["donor-" + src][
                int(task.matches[w][-3:]), int(v if arm == "same" else not v)
            ]
            for w, v in pairs
        ]
    )
    kind = "opposite" if arm in base.LANGS else arm
    delta = base.intervention(kind, receiver, values, line, lang, fixed, seed)
    chart = base.chart(line, lang)
    before = base.coordinates(receiver, chart)
    delta_coords = base.coordinates(delta, chart)
    if kind in ("opposite", "same"):
        torch.testing.assert_close(before + delta_coords, values, atol=2e-4, rtol=1e-4)
    elif kind == "fixed":
        torch.testing.assert_close(delta_coords, fixed, atol=2e-4, rtol=1e-4)
    return delta, before.tolist(), delta_coords.tolist()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--target", choices=base.LANGS, default="fr")
    args = parser.parse_args()
    lang = args.target
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    tok = model.tokenizer(cfg)
    tok.chat_template = base.MONOLINGUAL_CHAT
    panel = design.panel(lang)
    validate(tok, panel, lang)
    path = PARENT / f"{lang}-axes.pt"
    parent = json.loads((PARENT / "manifest.json").read_text())
    if (
        sha(path)
        != {
            "fr": "9abd7e47454fd188d1ae26cab3b6bef09d3c33ed0b5013289f1932a23b283e97",
            "en": "153383c7b5cab94f28584114021eddcc01b968b9dbe0bc6d78b1e9e51a758286",
            "zh": "815415951c83de5c4f4733e5f86c3a6e1a1c83db1fedced8fb968fd762358ef2",
        }[lang]
        or parent["config"] != cfg
        or LAYER != 20
    ):
        raise ValueError("Changed basis or configuration")
    manifest = {
        "target": lang,
        "axes": sha(path),
        "config": cfg,
        "layer": LAYER,
        "panels": digest(panel),
        "arms": list(ARMS),
        "parent": sha(PARENT / "manifest.json"),
        "scripts": [
            sha(Path(f))
            for f in (
                __file__,
                design.__file__,
                design.design.__file__,
                base.__file__,
                base.data.__file__,
            )
        ],
        "seed": 93,
        "batch": 32,
    }
    print("Manifest", digest(manifest), flush=True)
    if args.cpu_check:
        return
    out = args.out
    check_run(out, manifest, args.resume)
    if (out / "status.json").exists():
        raise ValueError("Run already complete")
    if not (out / "environment.json").exists():
        preflight(out)
    save(out / "panel.json", panel)
    start = perf_counter()
    net = model.load(cfg)
    axes = torch.load(path, map_location=net.device, weights_only=True)
    task = Assay(net, tok, panel, lang, design.QUERIES)
    results = []
    for arm in ARMS:
        shard = out / (arm + ".json")
        if not shard.exists():
            records = []
            for i in range(0, len(task.keys), 32):
                keys = task.keys[i : i + 32]
                batch = [task.data[k] for k in keys]
                if arm == "clean":
                    preds = [task.clean[k] for k in keys]
                    extra = [{} for _ in keys]
                else:
                    pairs = [(w, v) for w, v, _ in keys[::2]]
                    dx, pre, shift = edit(task, axes, pairs, arm, 93 + i, lang)
                    preds = score(
                        batch, task.forward(keys, dx.repeat_interleave(2, dim=0))
                    )
                    norms = dx.norm(dim=(-2, -1)).tolist()
                    extra = [
                        {
                            "before": pre[j // 2],
                            "shift": shift[j // 2],
                            "norm": norms[j // 2],
                        }
                        for j in range(len(keys))
                    ]
                for (w, v, q), r, pred, stats in zip(
                    keys, batch, preds, extra, strict=True
                ):
                    records.append(
                        {
                            **pred,
                            **stats,
                            "arm": arm,
                            "world_id": w,
                            "donor": task.matches[w],
                            "visible": v,
                            "query": q,
                            "gold": r["gold"],
                            "codes": r["codes"],
                            "prompt_checksum": r["prompt_checksum"],
                        }
                    )
            save(shard, records)
        results.extend(json.loads(shard.read_text()))
        print(arm, len(results), round(perf_counter() - start, 1), flush=True)
    pd.DataFrame(results).to_parquet(out / "predictions.parquet", index=False)
    save(
        out / "status.json",
        {
            "complete": True,
            "manifest": digest(manifest),
            "rows": len(results),
            "hashes": {a: sha(out / (a + ".json")) for a in ARMS},
        },
    )


if __name__ == "__main__":
    main()
