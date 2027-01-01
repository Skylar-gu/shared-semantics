"""One-move, system-free Qwen challenge with foreign-only directions."""

import argparse
import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from calibration import fingerprint
from common_donor import chart
from prompt_screen import MONOLINGUAL_CHAT
from transport import coordinates, expand, verify_sites

from shared_computation import holdout as data
from shared_computation import model
from shared_computation.cache import atomic, save
from shared_computation.clause import align
from shared_computation.cli import check_run, digest, preflight
from shared_computation.holdout import LANGS
from shared_computation.patch import random_shift
from shared_computation.pilot import clock, profile
from shared_computation.score import encode, score
from shared_computation.selective import LAYER, QUERIES, Assay, training_panel

ARMS = ("opposite", "same", "random", "reverse")
PLAN = [(lang, lang, a) for lang in LANGS for a in (*ARMS, "identity", "fixed")] + [
    (s, t, a) for t, s in product(LANGS, repeat=2) if s != t for a in ARMS
]


def inputs(seed):
    pools, matches = data.panel(seed)
    result = {}
    for lang in LANGS:
        result["fit", lang] = training_panel(30, lang, ["observer"])
        for side, worlds in pools.items():
            qs = QUERIES if side == "recipient" else ["observer"]
            rows = [
                data.render(w, lang, q, v)
                for w, v, q in product(worlds, (False, True), qs)
            ]
            keys = (
                matches if side == "recipient" else {d: w for w, d in matches.items()}
            )
            result[side, lang] = worlds, keys, rows
    return result


def verify_chat(tok, r):
    expected = "<|im_start|>user\n" + r["text"] + "<|im_end|>\n<|im_start|>assistant\n"
    if (
        tok.decode(r["ids"], clean_up_tokenization_spaces=False) != expected
        or "<|im_" in r["text"]
    ):
        raise ValueError("Unexpected system message or chat boundary")


def validate(tok, panels):
    for (side, lang), (worlds, links, rows) in panels.items():
        ids = [w["world_id"] for w in worlds]
        if (
            ids != list(links)
            or len(ids) != (64 if side == "fit" else 96)
            or any(w["split"] != ("fit" if side == "fit" else "dev") for w in worlds)
        ):
            raise ValueError("Incorrect split, length or order")
        for i in range(0, len(rows), 128):
            encode(rows[i : i + 128], tok, 512)
        sites = align(rows)
        verify_sites(
            SimpleNamespace(sites=sites, data=dict(enumerate(rows))), tok, lang
        )
        prefixes = {}
        for r in rows:
            verify_chat(tok, r)
            prefix = r["ids"][: r["positions"]["event_end"] + 1]
            if prefixes.setdefault((r["world_id"], r["visible"]), prefix) != prefix:
                raise ValueError("Different query prefixes")
        if len(prefixes) != 2 * len(ids):
            raise ValueError("Missing world variant")
        print(side, lang, len(rows), max(r["tokens"] for r in rows), flush=True)


def pool_tokens(x, lang):
    if lang == "fr":
        return torch.stack(
            (
                x[..., 0, :],
                x[..., 1, :],
                (x[..., 2, :] + x[..., 3, :]) / 2**0.5,
                x[..., 4, :],
            ),
            -2,
        )
    return x


def foreign_fit(target, fits):
    """No recipient activations, scales or orientations in the estimated axes."""
    if set(fits) != set(LANGS) - {target} or target not in LANGS:
        raise ValueError("Need only the two other languages")
    means = []
    for lang in LANGS:
        if lang == target:
            continue
        x = fits[lang]
        if (
            x.shape[:3] != (64, 2, 5 if lang == "fr" else 4)
            or not torch.isfinite(x).all()
        ):
            raise ValueError("Invalid source fit")
        means.append(pool_tokens((x[:, 1] - x[:, 0]).mean(0), lang))
    means = torch.stack(means)
    summed = F.normalize(means, dim=-1).sum(0)
    if (summed.norm(dim=-1) < 1e-5).any() or (means.norm(dim=-1) < 1e-5).any():
        raise ValueError("Degenerate axis")
    lines = F.normalize(summed, dim=-1)
    fixed = (means.mean(0) * lines).sum(-1)
    return lines, fixed


def intervention(arm, receiver, donor, lines, lang, fixed, seed):
    """Each donor row is already assigned and selected without consulting logits."""
    projection = chart(lines, lang)
    if arm == "identity":
        return torch.zeros_like(receiver)
    if arm == "fixed":
        return expand(fixed, projection)
    if arm not in ARMS:
        raise ValueError(arm)
    dx = expand(donor - coordinates(receiver, projection), projection)
    if arm == "random":
        return random_shift(dx, torch.Generator(device=dx.device).manual_seed(seed))
    return -dx if arm == "reverse" else dx


def clean(task):
    return [
        {
            "render_id": task.data[k]["render_id"],
            "world_id": w,
            "visible": v,
            "query": q,
            "gold": task.data[k]["gold"],
            "codes": task.data[k]["codes"],
            **task.clean[k],
        }
        for k in task.keys
        for w, v, q in [k]
    ]


def raw(task):
    return torch.stack(
        [task.vectors[w, v] for w in task.matches for v in (False, True)]
    ).unflatten(0, (-1, 2))


def trial(task, donor, lines, fixed, src, tgt, arm, seed, out):
    folder = out / f"{src}-{tgt}-{arm}"
    folder.mkdir(exist_ok=True)
    records = []
    n_tokens = 0
    for i in range(0, len(task.keys), 32):
        keys = task.keys[i : i + 32]
        batch = [task.data[k] for k in keys]
        path = folder / f"{i:04d}.json"
        if not path.exists():
            pairs = [(w, v) for w, v, _ in keys[:: len(QUERIES)]]
            selected = [
                (task.matches[w], v if arm == "same" else not v) for w, v in pairs
            ]
            receiver = torch.stack([task.vectors[k] for k in pairs])
            values = (
                coordinates(
                    torch.stack([donor.vectors[k] for k in selected]), chart(lines, src)
                )
                if arm in ARMS
                else None
            )
            signed = torch.stack([-fixed if v else fixed for _, v in pairs])
            edit = intervention(arm, receiver, values, lines, tgt, signed, seed + i)
            shift = edit.repeat_interleave(len(QUERIES), dim=0)
            predictions = score(batch, task.forward(keys, shift))
            n_tokens += sum(r["tokens"] for r in batch)
            shard = []
            for j, (k, r, result) in enumerate(
                zip(keys, batch, predictions, strict=True)
            ):
                w, v, q = k
                d, b = selected[j // len(QUERIES)]
                dr = donor.data[d, b, "observer"]
                cf = task.data[w, not v, q]["gold"]
                base = task.clean[k]
                if (q == "observer") != (r["gold"] != cf) or set(dr["codes"]) & set(
                    r["codes"]
                ):
                    raise ValueError("Unexpected effect or overlapping letters")
                if arm == "identity" and result["logits"] != base["logits"]:
                    raise ValueError("No-op changed logits")
                a, c = (r["codes"].index(x) for x in (cf, r["gold"]))
                diff = (
                    result["logits"][a]
                    - result["logits"][c]
                    - base["logits"][a]
                    + base["logits"][c]
                )
                shard.append(
                    {
                        **result,
                        "source": src,
                        "target": tgt,
                        "arm": arm,
                        "query": q,
                        "world_id": w,
                        "visible": v,
                        "donor": d,
                        "donor_visible": b if arm in ARMS else None,
                        "render_id": r["render_id"],
                        "prompt_checksum": r["prompt_checksum"],
                        "codes": r["codes"],
                        "gold": r["gold"],
                        "cf_gold": cf,
                        "clean": base["pred"],
                        "clean_margin": base["margin"],
                        "clean_logits": base["logits"],
                        "margin_shift": diff,
                        "patch_norm": float(shift[j].norm()),
                        "donor_copy": result["top"]
                        == dr["code_ids"][dr["codes"].index(dr["gold"])],
                        "donor_ok": all(
                            donor.clean[d, vv, "observer"]["margin"] > 0
                            for vv in (False, True)
                        ),
                        "recipient_pair_ok": all(
                            task.clean[w, vv, "observer"]["margin"] > 0
                            for vv in (False, True)
                        ),
                    }
                )
            save(path, shard)
        shard = json.loads(path.read_text())
        if [
            (
                r["render_id"],
                r["prompt_checksum"],
                r["source"],
                r["target"],
                r["arm"],
                r["clean_logits"],
                r["donor"],
            )
            for r in shard
        ] != [
            (
                r["render_id"],
                r["prompt_checksum"],
                src,
                tgt,
                arm,
                task.clean[k]["logits"],
                task.matches[k[0]],
            )
            for k, r in zip(keys, batch, strict=True)
        ]:
            raise ValueError("Mismatched shard")
        records.extend(shard)
    return records, n_tokens


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=93)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    tok = model.tokenizer(cfg)
    tok.chat_template = MONOLINGUAL_CHAT
    panels = inputs(args.seed)
    validate(tok, panels)
    if args.cpu_check:
        return
    files = [
        Path(__file__),
        *[
            Path(__file__).with_name(k + ".py")
            for k in (
                "calibration",
                "common_donor",
                "prompt_screen",
                "transport",
                "holdout_report",
            )
        ],
        *[
            Path(model.__file__).with_name(k + ".py")
            for k in (
                "holdout",
                "model",
                "patch",
                "cache",
                "world",
                "render",
                "score",
                "splits",
                "selective",
                "clause",
            )
        ],
    ]
    manifest = {
        "config": cfg,
        "model": model.source(cfg),
        "seed": args.seed,
        "layer": LAYER,
        "gain": 1,
        "wrapper": tok.chat_template,
        "axes": "paired source-only normalized means",
        "rank_per_site": 1,
        "panels": {f"{s}-{l}": digest(p) for (s, l), p in panels.items()},
        "plan": [list(t) for t in PLAN],
        "code": {p.name: fingerprint(p) for p in files},
    }
    out = args.out
    check_run(out, manifest, args.resume)
    if not (out / "environment.json").exists():
        preflight(out)
    net = model.load(cfg)
    report = {
        "manifest": digest(manifest),
        "complete": False,
        "passed": None,
        "purpose": "development only",
        "finished": [],
        "summary": "summary.csv",
        "pairs": 96,
    }
    save(out / "status.json", report)
    started = clock()
    torch.cuda.reset_peak_memory_stats()
    tasks = {}
    tokens = 0
    for (side, lang), panel in panels.items():
        task = Assay(
            net, tok, panel, lang, QUERIES if side == "recipient" else ["observer"]
        )
        tasks[side, lang] = task
        save(out / f"{side}-{lang}-panel.json", panel)
        save(out / f"{side}-{lang}-clean.json", clean(task))
        tokens += sum(r["tokens"] for r in task.data.values())
    basis = {}
    for tgt in LANGS:
        lines, fixed = foreign_fit(
            tgt, {l: raw(tasks["fit", l]) for l in LANGS if l != tgt}
        )
        basis[tgt] = (lines, fixed)
        projected = {
            f"{s}-{l}": coordinates(raw(t), chart(lines, l)).cpu()
            for (s, l), t in tasks.items()
            if s != "fit" or l != tgt
        }
        atomic(
            out / f"{tgt}-axes.pt",
            {
                "lines": lines.cpu(),
                "fixed": fixed.cpu(),
                "projected": projected,
                "sources": [l for l in LANGS if l != tgt],
                "recipient": tgt,
            },
        )
    records = []
    for src, tgt, arm in PLAN:
        rows, n = trial(
            tasks["recipient", tgt],
            tasks["donor", src],
            *basis[tgt],
            src,
            tgt,
            arm,
            args.seed,
            out,
        )
        records.extend(rows)
        tokens += n
        report["finished"].append([src, tgt, arm])
        save(out / "status.json", report)
        print(src, tgt, arm, len(rows), flush=True)
    report["profile"] = profile(started, tokens)
    pd.DataFrame(records).to_parquet(out / "interventions.parquet", index=False)
    from holdout_report import report as summarize

    summarize(out)
    report["complete"] = True
    save(out / "status.json", report)


if __name__ == "__main__":
    main()
