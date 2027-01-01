"""One-move development calibration followed by a fresh lexical challenge."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from shared_computation import model, render
from shared_computation.cache import save
from shared_computation.clause import development_panel
from shared_computation.cli import check_run, digest, preflight
from shared_computation.patch import random_shift
from shared_computation.pilot import clock, profile
from shared_computation.score import score
from shared_computation.selective import QUERIES, Assay, project

NAMES = {
    "en": "Julia Leo Sarah David",
    "fr": "Julia Léo Sarah David",
    "zh": "小安 小宁 小雨 小文",
}
OBJECTS = {
    "en": "the book|the cup|the pencil|the toy",
    "fr": "le livre|la tasse|le crayon|le jouet",
    "zh": "书|杯子|铅笔|玩具",
}
COLORS = {
    "en": "gold silver turquoise navy lavender crimson",
    "fr": "dorée argentée turquoise bleu marine lavande écarlate",
    "zh": "金 银 青 深蓝 淡紫 深红",
}
# Preserve the exact old panel for validating historical run hashes only.
V2_COLORS = {
    "en": tuple(COLORS["en"].split()),
    "fr": ("dorée", "argentée", "turquoise", "bleu marine", "lavande", "écarlate"),
    "zh": tuple(COLORS["zh"].split()),
}
SCALES = (1.0, 0.85, 0.70)


def challenge(*, version=2):
    """Version 1 reproduces the archived panel. Use version 2 for new data."""
    if version not in (1, 2):
        raise ValueError("Unknown challenge version")
    palette = COLORS if version == 1 else V2_COLORS
    if version == 2 and any(
        not isinstance(labels, tuple)
        or len(labels) != 6
        or len(set(labels)) != 6
        or any(not item or item.strip() != item for item in labels)
        for labels in palette.values()
    ):
        raise ValueError("Expected six distinct whole labels")
    worlds, matches, _ = development_panel(31)
    for w in worlds:
        w["codes"] = list("MNO" if w["codes"][0] == "G" else "PQR")
    with (
        patch.dict(render.NAMES, NAMES),
        patch.dict(render.OBJECTS, OBJECTS),
        patch.dict(render.COLORS, palette),
    ):
        rows = [
            render.render(w, l, "explicit", q, v)
            for w in worlds
            for l in NAMES
            for v in [False, True]
            for q in QUERIES
        ]
    return worlds, matches, rows


def replay_challenge(path):
    """Select by the parent content hash so v1 and v2 cannot be pooled."""
    manifest = json.loads((path / "manifest.json").read_text())
    expected = manifest["inputs"]["panels"]["fresh"]
    for version in (2, 1):
        panel = challenge(version=version)
        if digest(panel) == expected:
            return panel
    raise ValueError("Unrecognized calibration panel")


def summarize(rows):
    t = [r for r in rows if r["query"] == "observer"]
    if any((r["query"] == "observer") != (r["gold"] != r["cf_gold"]) for r in rows):
        raise ValueError("Invalid change")
    valid = [r for r in t if r["donor_ok"] and r["clean"] == r["gold"]]
    hits = lambda group: sum(r["pred"] == r["cf_gold"] for r in group)
    counts = {}
    for q in QUERIES[1:]:
        g = [r for r in rows if r["query"] == q]
        counts[q] = sum(r["pred"] == r["clean"] for r in g)
    paired = {r["world_id"] for r in t if r["clean"] != r["gold"]}
    n = len(t)
    if (
        n == 0
        or len({(r["world_id"], r["visible"], r["query"]) for r in rows}) != 4 * n
        or len(rows) != 4 * n
    ):
        raise ValueError("Incomplete panel")
    output = {
        "n": n,
        "clean_pairs": n // 2 - len(paired),
        "clean_observer": sum(r["clean"] == r["gold"] for r in t),
        "clean_physical": sum(
            r["clean"] == r["gold"] for r in rows if r["query"] == "physical"
        ),
        "preserved": counts,
        "eligible": len(valid),
        "hits": hits(valid),
        "all_hits": hits(t),
        "copy": sum(r["donor_copy"] for r in t),
    }
    for v in (False, True):
        group = [r for r in valid if r["visible"] == v]
        output["seen" if v else "missed"] = [hits(group), len(group)]
    return output


def passes(s, shams=()):
    n = s["n"]
    return bool(
        s["eligible"]
        and s["clean_pairs"] >= 0.75 * n / 2
        and min(s["clean_physical"], s["clean_observer"]) >= 0.8 * n
        and min(s["preserved"].values()) >= 0.90 * n
        and s["hits"] >= 0.70 * s["eligible"]
        and s["copy"] < 0.05 * n
        and min(s["seen"][1], s["missed"][1]) > 0
        and all(
            s["hits"] - x["hits"] >= 0.30 * s["eligible"]
            and s["eligible"] == x["eligible"]
            for x in shams
        )
    )


def load_basis(root, lang, cfg):
    state = torch.load(root / lang / "basis.pt", weights_only=True, map_location="cpu")
    if (
        state["config"] != cfg
        or state["language"] != lang
        or state["queries"] != QUERIES
        or state["layer"] != 20
        or state["rank"] != 1
    ):
        raise ValueError("incompatible basis")
    from shared_computation.selective import training_panel

    if state["fit_hash"] != digest(training_panel(30, lang, QUERIES)[0]):
        raise ValueError("unverified fit data")
    return state["trained"]


@torch.no_grad()
def evaluate(task, lang, folder, arm, shift_fn, donor=None):
    donor = task if donor is None else donor
    folder.mkdir(exist_ok=True, parents=True)
    records = []
    for i in range(0, len(task.keys), 32):
        keys = task.keys[i : i + 32]
        path = folder / f"{arm}_{i:04d}.json"
        batch = [task.data[k] for k in keys]
        if not path.exists():
            shift = shift_fn(keys, i)
            if not torch.equal(shift, shift[::4].repeat_interleave(4, dim=0)):
                raise ValueError("query-specific edit")
            results = score(batch, task.forward(keys, shift))
            shard = []
            for key, r, p, norm in zip(
                keys, batch, results, shift.flatten(1).norm(dim=1).tolist(), strict=True
            ):
                w, v, q = key
                d = task.matches[w]
                source = donor.data[d, not v, "observer"]
                base = task.clean[key]
                cf = task.data[w, not v, q]["gold"]
                a, b = r["codes"].index(cf), r["codes"].index(r["gold"])
                if set(source["codes"]) & set(r["codes"]):
                    raise ValueError("donor leakage")
                shard.append(
                    {
                        **p,
                        "render_id": r["render_id"],
                        "world_id": w,
                        "donor": d,
                        "visible": v,
                        "query": q,
                        "language": lang,
                        "arm": arm,
                        "gold": r["gold"],
                        "cf_gold": cf,
                        "clean": base["pred"],
                        "clean_logits": base["logits"],
                        "clean_probabilities": base["probabilities"],
                        "patch_norm": norm,
                        "codes": r["codes"],
                        "prompt_checksum": r["prompt_checksum"],
                        "margin_shift": p["logits"][a]
                        - p["logits"][b]
                        - base["logits"][a]
                        + base["logits"][b],
                        "donor_copy": p["top"]
                        == source["code_ids"][source["codes"].index(source["gold"])],
                        "donor_ok": all(
                            donor.clean[d, vv, "observer"]["correct"]
                            for vv in (False, True)
                        ),
                    }
                )
            save(path, shard)
        shard = json.loads(path.read_text())
        if [(r["render_id"], r["prompt_checksum"]) for r in shard] != [
            (r["render_id"], r["prompt_checksum"]) for r in batch
        ]:
            raise ValueError("Shard mismatch")
        records.extend(shard)
    return summarize(records)


def fingerprint(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def start(args, cfg, paths, inputs):
    manifest = {
        "config": cfg,
        "model": model.source(cfg),
        "inputs": inputs,
        "code": {
            p.name: fingerprint(p)
            for p in [*Path(model.__file__).parent.glob("*.py"), *paths]
        },
    }
    check_run(args.out, manifest, args.resume)
    if not (args.out / "environment.json").exists():
        preflight(args.out)
    return {
        "manifest": digest(manifest),
        "passed": None,
        "reason": "Exploratory development only",
        "results": {},
    }


def options():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--bases", type=Path, default=Path("runs/protected"))
    return parser


def main():
    parser = options()
    parser.add_argument("--version", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    panels = {"dev": development_panel(30), "fresh": challenge(version=args.version)}
    status = start(
        args,
        cfg,
        [Path(__file__)],
        {
            "panels": {k: digest(x) for k, x in panels.items()},
            "bases": {l: fingerprint(args.bases / l / "basis.pt") for l in NAMES},
        },
    )
    bases = {l: load_basis(args.bases, l, cfg) for l in NAMES}
    tok = model.tokenizer(cfg)
    net = model.load(cfg)
    for lang in ["zh", "en", "fr"]:
        basis = bases[lang].to(net.device)
        result = {}
        selected = None
        for split, records in panels.items():
            folder = args.out / lang / split
            torch.cuda.reset_peak_memory_stats()
            begin = clock()
            task = Assay(net, tok, records, lang, QUERIES)
            save(
                args.out / f"{lang}_{split}.json",
                [r for r in records[2] if r["language"] == lang],
            )

            def run(scale, arm, task=task, folder=folder, basis=basis, lang=lang):
                def shift(keys, i):
                    x = scale * project(task.delta(keys), basis)
                    if arm == "random":
                        return random_shift(
                            x[::4], torch.Generator(device=x.device).manual_seed(30 + i)
                        ).repeat_interleave(4, dim=0)
                    return -x if arm == "reverse" else x

                return evaluate(task, lang, folder, arm, shift)

            scales = SCALES if split == "dev" else (selected or 1.0,)
            trials = {str(s): run(s, f"scale{s}") for s in scales}
            if split == "dev":
                selected = next((s for s in scales if passes(trials[str(s)])), None)
                result["scale"] = selected
            active = selected or 1.0
            shams = [run(active, a) for a in ("random", "reverse")]
            ok = selected is not None and passes(trials[str(active)], shams)
            result[split] = {
                "trials": trials,
                "random": shams[0],
                "reverse": shams[1],
                "passed": ok,
                "profile": profile(
                    begin,
                    sum(r["tokens"] for r in task.data.values()) * (3 + len(scales)),
                ),
            }
            print(lang, split, trials, "pass", ok, flush=True)
            status["results"][lang] = result
            save(args.out / "status.json", status)
    status["qualified"] = [
        l
        for l, r in status["results"].items()
        if r["dev"]["passed"] and r["fresh"]["passed"]
    ]
    status["passed"] = len(status["qualified"]) == 3
    status["reason"] = (
        "One-move development and lexical challenge with per-question gates"
    )
    save(args.out / "status.json", status)


if __name__ == "__main__":
    main()
