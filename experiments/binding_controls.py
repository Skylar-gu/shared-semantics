"""Paired format and empty-box controls with the frozen sign-supplied shift."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import french_binding as runner
import qwen_holdout as base
import torch
import yaml

from shared_computation import binding_controls as design
from shared_computation import model
from shared_computation.cache import save
from shared_computation.cli import check_run, digest, preflight
from shared_computation.score import encode, score
from shared_computation.selective import LAYER, Assay


def validate(tok, panel, lang):
    worlds, links, rows = panel
    if len(links) != len(worlds) or len(links) != 576 or len(rows) != 2304:
        raise ValueError("Wrong linked panel")
    for start in range(0, len(rows), 128):
        encode(rows[start : start + 128], tok, 512)
    sites = base.align(rows)
    base.verify_sites(
        SimpleNamespace(sites=sites, data=dict(enumerate(rows))), tok, lang
    )
    for row in rows:
        base.verify_chat(tok, row)
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if (
            a["ids"][: a["positions"]["event_end"] + 1]
            != b["ids"][: b["positions"]["event_end"] + 1]
        ):
            raise ValueError("Different query prefix")
    print("Validated", lang, len(rows), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--targets", nargs="+", choices=base.LANGS, required=True)
    parser.add_argument("--cpu-check", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    tok = model.tokenizer(cfg)
    tok.chat_template = base.MONOLINGUAL_CHAT
    net = None
    for lang in args.targets:
        panel = design.panel(lang)
        validate(tok, panel, lang)
        path = runner.PARENT / f"{lang}-axes.pt"
        parent = json.loads((runner.PARENT / "manifest.json").read_text())
        if cfg != parent["config"] or LAYER != 20 or parent["layer"] != LAYER:
            raise ValueError("Changed model or layer")
        manifest = {
            "target": lang,
            "panels": digest(panel),
            "config": cfg,
            "layer": LAYER,
            "axes": runner.sha(path),
            "arms": ["clean", "fixed"],
            "forms": list(design.FORMS),
            "scripts": [
                runner.sha(Path(f))
                for f in (
                    __file__,
                    design.__file__,
                    runner.__file__,
                    base.__file__,
                    base.data.__file__,
                )
            ],
            "batch": 32,
        }
        print("Manifest", digest(manifest), flush=True)
        if args.cpu_check:
            continue
        out = args.out / lang
        check_run(out, manifest, False)
        preflight(out)
        save(out / "panel.json", panel)
        start = perf_counter()
        if net is None:
            net = model.load(cfg)
        axes = torch.load(path, map_location=net.device, weights_only=True)
        if axes["recipient"] != lang or set(axes["sources"]) != set(base.LANGS) - {
            lang
        }:
            raise ValueError("Wrong axes")
        task = Assay(net, tok, panel, lang, design.QUERIES)
        save(out / "clean.json", base.clean(task))
        print(lang, "clean", round(perf_counter() - start, 1), flush=True)
        results = []
        for i in range(0, len(task.keys), 32):
            keys = task.keys[i : i + 32]
            pairs = [(w, v) for w, v, _ in keys[::2]]
            dx, before, shift = runner.edit(task, axes, pairs, "fixed", 93 + i, lang)
            batch = [task.data[k] for k in keys]
            preds = score(batch, task.forward(keys, dx.repeat_interleave(2, dim=0)))
            for j, ((w, v, q), row, pred) in enumerate(
                zip(keys, batch, preds, strict=True)
            ):
                results.append(
                    {
                        **pred,
                        "world_id": w,
                        "visible": v,
                        "query": q,
                        "gold": row["gold"],
                        "render_id": row["render_id"],
                        "codes": row["codes"],
                        "before": before[j // 2],
                        "shift": shift[j // 2],
                    }
                )
        save(out / "fixed.json", results)
        save(
            out / "status.json",
            {
                "complete": True,
                "manifest": digest(manifest),
                "hashes": {
                    f: runner.sha(out / f)
                    for f in ("fixed.json", "clean.json", "panel.json")
                },
            },
        )
        print(lang, "fixed", round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    main()
