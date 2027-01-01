"""Sequential local language screens, external evaluation and Mandarin span test."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
import yaml

from . import african, external, mandarin, model
from .cache import atomic, save
from .cli import check_run, digest, preflight
from .evaluate import metrics
from .patch import random_shift
from .pilot import clock, profile
from .score import encode, score
from .selective import Assay


def summarize(rows):
    frame = pd.DataFrame(rows)
    groups = []
    for (lang, condition, q), g in frame.groupby(["language", "template", "query"]):
        entry = {
            "language": lang,
            "condition": condition,
            "query": q,
            "n": len(g),
            "correct": int(g.correct.sum()),
            "top_correct": int(g.top_correct.sum()),
            "mean_outside": g.outside.mean(),
            "mean_tokens": g.tokens.mean(),
        }
        if "visible" in frame:
            pairs = g.pivot(
                index=["world_id", "other_visible"]
                if "other_visible" in g
                else "world_id",
                columns="visible",
                values="correct",
            )
            if pairs.isna().any().any() or pairs.shape[1] != 2:
                raise ValueError("Missing pairs")
            entry.update(
                pairs=len(pairs),
                both=int(pairs.all(axis=1).sum()),
                seen=int(pairs[True].sum()),
                unseen=int(pairs[False].sum()),
            )
        groups.append(entry)
    return pd.DataFrame(groups)


@torch.no_grad()
def behavior(net, tok, rows, name, out, *, token_limit=None):
    if len({r["render_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate ID")
    for i in range(0, len(rows), 128):
        encode(rows[i : i + 128], tok, token_limit or (768 if name == "reading" else 512))
    folder = out / name
    folder.mkdir(exist_ok=True)
    records = []
    rows.sort(key=lambda r: -r["tokens"])
    i = 0
    tokens = 0
    torch.cuda.reset_peak_memory_stats()
    start = clock()
    while i < len(rows):
        n = 2 if i == 0 else min(32, 6000 // rows[i]["tokens"])
        batch = rows[i : i + n]
        shard = folder / f"{i:05}.json"
        if not shard.exists():
            logits = net(
                **model.inputs(batch, tok, net.device), logits_to_keep=1
            ).logits[:, -1]
            saved = []
            for r, s in zip(batch, score(batch, logits), strict=True):
                keep = {k: v for k, v in r.items() if k not in ("ids", "text", "spans")}
                saved.append(
                    {
                        **keep,
                        **s,
                        "top_correct": s["top"]
                        == r["code_ids"][r["codes"].index(r["gold"])],
                    }
                )
                tokens += r["tokens"]
            save(shard, saved)
            if i == 0:
                save(folder / "first.profile", profile(start, tokens))
        saved = json.loads(shard.read_text())
        if [r["render_id"] for r in saved] != [r["render_id"] for r in batch]:
            raise ValueError("Unmatched shard")
        records.extend(saved)
        i += len(batch)
    table = summarize(records)
    atomic(out / f"{name}.csv", table.to_csv(index=False))
    print(name, table.to_string(index=False), flush=True)
    return {
        "prompts": len(records),
        "path": name + ".csv",
        "max_tokens": rows[0]["tokens"],
        "profile": profile(start, tokens),
    }


@torch.no_grad()
def patch(net, tok, seed, out):
    from .mandarin import QUERIES

    worlds, matches, rows = mandarin.single(seed)
    rows = [r for r in rows if r["template"] == "equal" and r["query"] in QUERIES]
    # The superclass starts on the LAST cue token. Include the first token too.
    task = Assay(net, tok, (worlds, matches, rows), "zh", QUERIES)
    for r in rows:
        start = r["positions"]["visibility"] - 1
        end = r["positions"]["event_end"]
        cue = r["text"][slice(*r["spans"]["visibility"])]
        if (
            tok.decode(r["ids"][start : start + 2]) != cue
            or tok.decode(r["ids"][start + 2 : end + 1]) != "这次移动。\n"
        ):
            raise ValueError("Unexpected Mandarin token alignment")
        r["positions"]["first_cue"] = start
    task.sites = ["first_cue", *task.sites]
    if len(task.sites) != 5:
        raise ValueError("Unexpected clause width")
    from .cache import capture

    keys = [k for k in task.keys if k[2] == "observer"]
    for i in range(0, len(keys), 32):
        chunk = keys[i : i + 32]
        batch = [task.data[k] for k in chunk]
        with capture(net, batch, [20], task.sites) as features:
            net(**model.inputs(batch, tok, net.device), logits_to_keep=1)
        for k, x in zip(chunk, features[0], strict=True):
            task.vectors[k[:2]] = x.float().clone()
    folder = out / "patch"
    folder.mkdir(exist_ok=True)
    arms = ["whole", "post", "whole_noise", "post_noise"]
    result = {arm: [] for arm in arms}
    for i in range(0, len(task.keys), 32):
        chunk = task.keys[i : i + 32]
        batch = [task.data[k] for k in chunk]
        delta = task.delta(chunk)
        noise = random_shift(
            delta[::4], torch.Generator(device=net.device).manual_seed(seed + i)
        ).repeat_interleave(4, dim=0)
        for arm in arms:
            path = folder / f"{arm}_{i:04}.json"
            if not path.exists():
                dx = (noise if arm.endswith("noise") else delta).clone()
                if arm.startswith("post"):
                    dx[:, :2] = 0
                predictions = score(batch, task.forward(chunk, dx))
                saved = []
                for k, r, p, norm in zip(
                    chunk,
                    batch,
                    predictions,
                    dx.flatten(1).norm(dim=1).tolist(),
                    strict=True,
                ):
                    w, v, q = k
                    d = matches[w]
                    saved.append(
                        {
                            **p,
                            "world_id": w,
                            "donor": d,
                            "visible": v,
                            "query": q,
                            "render_id": r["render_id"],
                            "clean": task.clean[k]["pred"],
                            "gold": r["gold"],
                            "cf_gold": task.data[w, not v, q]["gold"],
                            "donor_ok": all(
                                task.clean[d, b, "observer"]["correct"]
                                for b in (True, False)
                            ),
                            "patch_norm": norm,
                        }
                    )
                save(path, saved)
            saved = json.loads(path.read_text())
            if [r["render_id"] for r in saved] != [r["render_id"] for r in batch]:
                raise ValueError("Unmatched patch")
            result[arm].extend(saved)
    summary = {}
    for arm, records in result.items():
        summary[arm] = {
            "metrics": metrics(records),
            "preserved": {
                q: sum(r["pred"] == r["clean"] for r in records if r["query"] == q)
                for q in QUERIES[1:]
            },
        }
    save(out / "patch.json", summary)
    print(summary, flush=True)
    return {"prompts": len(rows), "path": "patch.json"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=30)
    parser.add_argument("--resume", action="store_true")
    a = parser.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    out = a.out
    external.files()
    builds = {
        "single": mandarin.single(a.seed)[2],
        "two": list(mandarin.two(a.seed)),
        "tom": list(external.tom()),
        "patch": None,
        "africa": african.panel(a.seed),
        "reading": list(external.reading(a.seed)),
    }
    manifest = {
        "config": cfg,
        "model": model.source(cfg),
        "seed": a.seed,
        "rows": {k: digest(x) for k, x in builds.items()},
        "files": Path("configs/external.sha256").read_text(),
        "source": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.glob("*.py")
        },
    }
    check_run(out, manifest, a.resume)
    if not (out / "environment.json").exists():
        preflight(out)
    tok = model.tokenizer(cfg)
    net = model.load(cfg)
    status = {
        "manifest": digest(manifest),
        "passed": None,
        "reason": "Development, external evaluation and exploratory screening only",
    }
    if (out / "status.json").exists():
        status = json.loads((out / "status.json").read_text())
    for name, rows in builds.items():
        if name in status and (out / status[name]["path"]).exists():
            continue
        status[name] = (
            patch(net, tok, a.seed, out)
            if name == "patch"
            else behavior(net, tok, rows, name, out)
        )
        save(out / "status.json", status)


if __name__ == "__main__":
    main()
