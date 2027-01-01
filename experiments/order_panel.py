"""Same Qwen block-20 edit in six response orders. Ordinary one-question prompts."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import french_binding as runner
import qwen_holdout as base
import torch
import yaml

from shared_computation import model
from shared_computation import order_panel as design
from shared_computation.cache import save
from shared_computation.cli import check_run, digest, preflight
from shared_computation.fresh_mandarin import GAIN
from shared_computation.score import encode, score
from shared_computation.selective import QUERIES, Assay

HASHES = {
    "en": "153383c7b5cab94f28584114021eddcc01b968b9dbe0bc6d78b1e9e51a758286",
    "fr": "9abd7e47454fd188d1ae26cab3b6bef09d3c33ed0b5013289f1932a23b283e97",
    "zh": "815415951c83de5c4f4733e5f86c3a6e1a1c83db1fedced8fb968fd762358ef2",
}
ARMS = ("clean", "common", "local")
CONTROLS = ("same", "random", "reverse")


def prepare(tok, lang):
    panels = design.panels(lang)
    base.validate(tok, {(k, lang): p for k, p in panels.items()})
    rows = panels["recipient"][2]
    all_orders = [rows]
    for order in design.ORDERS[1:]:
        perm = [design.reorder(r, order) for r in rows]
        for j in range(0, len(rows), 128):
            encode(perm[j : j + 128], tok, 512)
        base.align(perm)
        for a, b in zip(rows, perm, strict=True):
            base.verify_chat(tok, b)
            stop = a["positions"]["event_end"] + 1
            if a["ids"][:stop] != b["ids"][:stop] or a["code_ids"] != b["code_ids"]:
                raise ValueError("Edit prefix or continuation changed")
        all_orders.append(perm)
    if len({r["prompt_checksum"] for order in all_orders for r in order}) != 4608:
        raise ValueError("Duplicate prompt")
    return panels, all_orders


def edits(target, donor, lang, local, common):
    chart = base.chart(local["lines"], lang)
    common_dx = base.expand(common["fixed"], base.chart(common["lines"], lang))
    values = {a: [] for a in (*ARMS, *CONTROLS)}
    gain = GAIN if lang == "zh" else 1.0
    for start in range(0, len(target.keys), 32):
        pairs = [(w, v) for w, v, _ in target.keys[start : start + 32 : 4]]
        receiver = torch.stack([target.vectors[p] for p in pairs])
        values["clean"].append(torch.zeros_like(receiver))
        values["common"].append(
            torch.stack([-common_dx if v else common_dx for w, v in pairs])
        )
        for arm in ("local", *CONTROLS):
            sender = torch.stack(
                [
                    donor.vectors[target.matches[w], v if arm == "same" else not v]
                    for w, v in pairs
                ]
            )
            dx = base.intervention(
                "opposite" if arm == "local" else arm,
                receiver,
                base.coordinates(sender, chart),
                local["lines"],
                lang,
                None,
                147 + start,
            )
            values[arm].append(dx * gain)
    return {a: torch.cat(v) for a, v in values.items()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--targets", nargs="+", choices=design.LANGS, required=True)
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    tok = model.tokenizer(cfg)
    tok.chat_template = base.MONOLINGUAL_CHAT
    net = None
    for lang in args.targets:
        panels, orders = prepare(tok, lang)
        paths = [runner.PARENT / f"{k}-axes.pt" for k in (lang, "zh")]
        if [runner.sha(p) for p in paths] != [
            HASHES[lang],
            HASHES["zh"],
        ] or cfg != json.loads((runner.PARENT / "manifest.json").read_text())["config"]:
            raise ValueError("Changed basis or model")
        meta = {
            "lang": lang,
            "gain": GAIN if lang == "zh" else 1.0,
            "layer": 20,
            "config": cfg,
            "hashes": [runner.sha(p) for p in paths],
            "seed": 147,
            "batch": 32,
            "orders": [list(o) for o in design.ORDERS],
            "panel": digest(panels),
            "code": [
                runner.sha(Path(f))
                for f in (
                    __file__,
                    design.__file__,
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
            raise ValueError("Already complete")
        if not (out / "environment.json").exists():
            preflight(out)
        start = perf_counter()
        save(out / "panels.json", panels)
        if net is None:
            net = model.load(cfg)
        local, common = [
            torch.load(p, map_location=net.device, weights_only=True) for p in paths
        ]
        target = Assay(net, tok, panels["recipient"], lang, QUERIES)
        donor = Assay(net, tok, panels["donor"], lang, ["observer"])
        save(out / "donor.json", base.clean(donor))
        chart = base.chart(local["lines"], lang)
        dx = edits(target, donor, lang, local, common)
        save(
            out / "edits.json",
            {
                "values": {
                    k: base.coordinates(base.raw(t), chart).tolist()
                    for k, t in (("recipient", target), ("donor", donor))
                },
                "norm": {a: x.norm(dim=(-2, -1)).tolist() for a, x in dx.items()},
                "shifts": {
                    a: base.coordinates(
                        x, base.chart(common["lines"], lang) if a == "common" else chart
                    ).tolist()
                    for a, x in dx.items()
                },
            },
        )
        files = ["panels.json", "donor.json", "edits.json"]
        for index, rows in enumerate(orders):
            target.data = {(r["world_id"], r["visible"], r["query"]): r for r in rows}
            if list(target.data) != target.keys:
                raise ValueError("Unmatched prompts")
            for arm in (*ARMS, *(CONTROLS if index == 0 else ())):
                name = f"{index}-{arm}.json"
                files.append(name)
                if (out / name).exists():
                    continue
                result = []
                for i in range(0, len(target.keys), 32):
                    keys = target.keys[i : i + 32]
                    batch = rows[i : i + 32]
                    if index == 0 and arm == "clean":
                        pred = [target.clean[k] for k in keys]
                    else:
                        shift = dx[arm][i // 4 : i // 4 + 8].repeat_interleave(4, dim=0)
                        pred = score(batch, target.forward(keys, shift))
                    result.extend(
                        {**p, "id": r["render_id"], "hash": r["prompt_checksum"]}
                        for p, r in zip(pred, batch, strict=True)
                    )
                save(out / name, result)
                print(
                    lang,
                    index,
                    arm,
                    len(result),
                    round(perf_counter() - start, 1),
                    flush=True,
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
