"""Reciprocal length and axial-component substitutions, without a gain search."""

import argparse
import json
from pathlib import Path

import french_binding as runner
import qwen_holdout as base
import torch
import yaml

from shared_computation import model
from shared_computation.cache import save
from shared_computation.cli import check_run, digest, preflight
from shared_computation.score import score
from shared_computation.selective import Assay
from shared_computation.translated_binding import QUERIES, panel

ARMS = ("en", "zh", "zh_en_length", "en_zh_length", "zh_en_axis", "en_zh_axis")


def crossover(en, zh, fixed):
    if not en.shape == zh.shape == fixed.shape or en.ndim != 3:
        raise ValueError("Unmatched vector batches")

    def length(x):
        return x.norm(dim=(1, 2), keepdim=True)

    for x in (en, zh, fixed):
        if not torch.isfinite(x).all() or (length(x) < 1e-6).any():
            raise ValueError("Degenerate direction")
    unit = fixed / length(fixed)
    difference = ((en - zh) * unit).sum((1, 2), keepdim=True) * unit
    return {
        "en": en,
        "zh": zh,
        "zh_en_length": zh * (length(en) / length(zh)),
        "en_zh_length": en * (length(zh) / length(en)),
        "zh_en_axis": zh + difference,
        "en_zh_axis": en - difference,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    worlds, links, rows = panel("zh")
    selected = worlds[:96]
    ids = [w["world_id"] for w in selected]
    if any(not w.endswith(("bind-0000", "bind-0001")) for w in ids):
        raise ValueError("Wrong layouts")
    records = (
        selected,
        {k: links[k] for k in ids},
        [r for r in rows if r["world_id"] in ids],
    )
    path = runner.PARENT / "zh-axes.pt"
    previous = Path("runs/binding-zh-jan01-v1")
    original = json.loads((previous / "manifest.json").read_text())
    if runner.sha(path) != original["axes"] or original["target"] != "zh":
        raise ValueError("Parent changed")
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    if cfg != original["config"]:
        raise ValueError("Configuration changed")
    manifest = {
        "axes": runner.sha(path),
        "target": "zh",
        "arms": list(ARMS),
        "parent": runner.sha(previous / "manifest.json"),
        "config": cfg,
        "inputs": digest(records),
        "code": runner.sha(Path(__file__)),
    }
    out = args.out
    check_run(out, manifest, False)
    preflight(out)
    tok = model.tokenizer(cfg)
    tok.chat_template = base.MONOLINGUAL_CHAT
    net = model.load(cfg)
    axes = torch.load(path, map_location=net.device, weights_only=True)
    task = Assay(net, tok, records, "zh", QUERIES)
    saved = json.loads((previous / "panel.json").read_text())[2]
    if records[2] != saved[:384]:
        raise ValueError("Mismatched anchor prompts")
    clean = base.clean(task)
    save(out / "clean.json", clean)
    results = {k: [] for k in ARMS}
    chart = base.chart(axes["lines"], "zh")
    for start in range(0, len(task.keys), 32):
        keys = task.keys[start : start + 32]
        pairs = [(w, v) for w, v, _ in keys[::2]]
        en, zh, fixed = (
            runner.edit(task, axes, pairs, a, 93 + start, "zh")[0]
            for a in ("en", "zh", "fixed")
        )
        for arm, dx in crossover(en, zh, fixed).items():
            values = base.coordinates(dx, chart).tolist()
            batch = [task.data[k] for k in keys]
            preds = score(batch, task.forward(keys, dx.repeat_interleave(2, dim=0)))
            for j, (r, pred) in enumerate(zip(batch, preds, strict=True)):
                results[arm].append(
                    {
                        **pred,
                        "shift": values[j // 2],
                        "render_id": r["render_id"],
                        "prompt_checksum": r["prompt_checksum"],
                    }
                )
        print("batch", start, flush=True)
    for arm, items in results.items():
        save(out / (arm + ".json"), items)
    save(
        out / "status.json",
        {
            "complete": True,
            "manifest": digest(manifest),
            "hashes": {a: runner.sha(out / (a + ".json")) for a in ("clean", *ARMS)},
        },
    )


if __name__ == "__main__":
    main()
