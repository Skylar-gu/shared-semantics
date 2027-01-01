"""Paired six-order test of question placement."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import order_panel as study
import torch
import yaml

from shared_computation import model, question_order
from shared_computation.cache import save
from shared_computation.cli import check_run, digest, preflight
from shared_computation.score import encode, score
from shared_computation.selective import Assay

base = study.base
design = study.design
runner = study.runner
queries = ["observer", "unrelated"]


def prepare(tok, lang):
    worlds, links, rows = design.panels(lang)["recipient"]
    rows = [r for r in rows if r["query"] in queries]
    variants = {}
    for j, order in enumerate(design.ORDERS):
        choices = [design.reorder(r, order) for r in rows]
        for name, group in (
            ("before", choices),
            ("after", [question_order.question_last(r) for r in choices]),
        ):
            for i in range(0, len(group), 128):
                encode(group[i : i + 128], tok, 512)
            base.align(group)
            variants[f"{j}-{name}"] = group
            for src, r in zip(variants["0-before"], group, strict=True):
                base.verify_chat(tok, r)
                stop = src["positions"]["event_end"] + 1
                if (
                    src["ids"][:stop] != r["ids"][:stop]
                    or src["code_ids"] != r["code_ids"]
                ):
                    raise ValueError("Prefix or choices mismatch")
    if (
        len({r["prompt_checksum"] for group in variants.values() for r in group})
        != 4608
    ):
        raise ValueError("Duplicates")
    return worlds, links, variants


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--targets", choices=design.LANGS, nargs="+", required=True)
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    tok = model.tokenizer(cfg)
    tok.chat_template = base.MONOLINGUAL_CHAT
    path = runner.PARENT / "zh-axes.pt"
    if (
        runner.sha(path) != study.HASHES["zh"]
        or cfg != json.loads((runner.PARENT / "manifest.json").read_text())["config"]
    ):
        raise ValueError("Changed basis or model")
    net = None
    for lang in args.targets:
        worlds, links, variants = prepare(tok, lang)
        meta = {
            "lang": lang,
            "layer": 20,
            "config": cfg,
            "basis": runner.sha(path),
            "seed": 147,
            "batch": 32,
            "orders": [list(o) for o in design.ORDERS],
            "panel": digest(variants),
            "code": [
                runner.sha(Path(f))
                for f in (
                    __file__,
                    question_order.__file__,
                    design.__file__,
                    study.__file__,
                    base.__file__,
                    design.fresh_mandarin.__file__,
                )
            ],
        }
        print(lang, digest(meta), flush=True)
        if args.cpu_check:
            continue
        out = args.out / lang
        check_run(out, meta, args.resume)
        if (out / "status.json").exists():
            raise ValueError("Complete")
        if not (out / "environment.json").exists():
            preflight(out)
        start = perf_counter()
        save(out / "variants.json", variants)
        if net is None:
            net = model.load(cfg)
        common = torch.load(path, map_location=net.device, weights_only=True)
        chart = base.chart(common["lines"], lang)
        dx = base.expand(common["fixed"], chart)
        task = Assay(net, tok, (worlds, links, variants["0-before"]), lang, queries)
        files = ["variants.json"]
        for condition, rows in variants.items():
            task.data = {(r["world_id"], r["visible"], r["query"]): r for r in rows}
            if list(task.data) != task.keys:
                raise ValueError("Unmatched prompts")
            for arm in ("clean", "common"):
                name = f"{condition}-{arm}.json"
                files.append(name)
                if (out / name).exists():
                    continue
                result = []
                for i in range(0, len(rows), 32):
                    batch = rows[i : i + 32]
                    keys = task.keys[i : i + 32]
                    shift = torch.stack([-dx if v else dx for w, v, q in keys])
                    if arm == "clean":
                        shift.zero_()
                    proj = base.coordinates(shift, chart).tolist()
                    if condition == "0-before" and arm == "clean":
                        pred = [task.clean[k] for k in keys]
                    else:
                        pred = score(batch, task.forward(keys, shift))
                    result.extend(
                        {
                            **p,
                            "id": r["render_id"],
                            "hash": r["prompt_checksum"],
                            "shift": s,
                        }
                        for r, p, s in zip(batch, pred, proj, strict=True)
                    )
                save(out / name, result)
                print(
                    lang, condition, arm, round(perf_counter() - start, 1), flush=True
                )
        save(
            out / "status.json",
            {
                "complete": True,
                "manifest": digest(meta),
                "hashes": {f: runner.sha(out / f) for f in files},
            },
        )


if __name__ == "__main__":
    main()
