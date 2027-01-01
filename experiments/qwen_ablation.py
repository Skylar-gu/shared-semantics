"""Leave-one-language-out Qwen coordinate erasure and linked shuffling."""

import argparse
import hashlib
import json
import time
from itertools import batched, product
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch
import yaml

from experiments import calibration
from shared_computation import ablation as ab
from shared_computation import cache, model, render, score
from shared_computation.clause import align, development_panel
from shared_computation.cli import check_run, digest, preflight
from shared_computation.das import require_fit
from shared_computation.selective import LAYER, QUERIES, training_panel
from shared_computation.splits import build_split

QUESTIONS = (*QUERIES, "visibility", "preference")
CHAT = """<|im_start|>user
{{ messages[0]['content'] }}<|im_end|>
<|im_start|>assistant
{{ '' }}"""
PREF = {
    "en": ("does not like", "likes", " this song", "Does {name} like this song?"),
    "fr": (
        "n’aime pas",
        "aime",
        " cette chanson",
        "Est-ce que {name} aime cette chanson ?",
    ),
    "zh": ("不喜欢", "喜欢", "这次音乐会", "{name}喜欢这次音乐会吗？"),
}
ENDINGS = {
    "en": ([" this", " move", ".\n"], [" this", " song", ".\n"]),
    "fr": ([" ce", " dé", "placement", ".\n"], [" cette", " ch", "anson", ".\n"]),
    "zh": (["这次", "移动", "。\n"], ["这次", "音乐会", "。\n"]),
}


def dev_rows():
    worlds, links, _ = development_panel(31)
    colors = calibration.V2_COLORS
    if any(not isinstance(x, tuple) or len(set(x)) != 6 for x in colors.values()):
        raise ValueError("Malformed color vocabulary")
    rows = {l: [] for l in ab.LANGS}
    with (
        patch.dict(render.NAMES, calibration.NAMES),
        patch.dict(render.OBJECTS, calibration.OBJECTS),
        patch.dict(render.COLORS, colors),
    ):
        for w in worlds:
            w["codes"] = list("MNO" if w["codes"][0] == "G" else "PQR")
            for lang, v, query in product(ab.LANGS, [False, True], QUESTIONS):
                q = "visibility" if query == "preference" else query
                r = render.render(w, lang, "explicit", q, v)
                text = r["text"]
                a = r["spans"]["visibility"][0]
                b = r["spans"]["visibility"][1]
                end = r["spans"]["event_end"][1]
                if query == "preference":
                    neg, pos, tail, question = PREF[lang]
                    name = text[slice(*r["spans"]["observer"])]
                    b = a + len(pos if v else neg)
                    opening = text[:a] + (pos if v else neg) + tail + text[end - 1]
                    end = len(opening)
                    text = "\n".join(
                        (opening, question.format(name=name), text.splitlines()[-1])
                    )
                    if r["gold"] != r["codes"][w["choice_order"].index(int(not v))]:
                        raise ValueError("Mismatched yes/no")
                rows[lang].append(
                    {
                        "language": lang,
                        "world_id": w["world_id"],
                        "query": query,
                        "visible": v,
                        "codes": r["codes"],
                        "gold": r["gold"],
                        "render_id": f"{w['world_id']}-disrupt-{lang}-{int(v)}-{query}",
                        "text": text,
                        "spans": {"visibility": [a, b], "event_end": [end - 1, end]},
                        "prompt_checksum": hashlib.sha256(text.encode()).hexdigest(),
                    }
                )
    if len(links) != 56 or len(worlds) != 56:
        raise ValueError("Incomplete development split")
    for lang in ab.LANGS:
        for i, batch in enumerate(batched(rows[lang], 4 * len(QUESTIONS))):
            w, d = batch[0]["world_id"], batch[2 * len(QUESTIONS)]["world_id"]
            if links[w] != d or links[d] != w or w == d:
                raise ValueError("Missing linked history")
            for r in batch:
                r["cluster"] = i
    return rows


def encode(tok, rows):
    for batch in batched(rows, 128):
        score.encode(batch, tok, 512)
    sites = align(rows)
    for r in rows:
        text = r["text"]
        prefix = "<|im_start|>user\n"
        if tok.decode(
            r["ids"]
        ) != prefix + text + "<|im_end|>\n<|im_start|>assistant\n" or r[
            "chat_offset"
        ] != len(prefix):
            raise ValueError("Unexpected system instruction or wrapper")
        ids = r["ids"]
        p = r["positions"]
        ending = [tok.decode([ids[p[s]]]) for s in sites[1:]]
        if ending != ENDINGS[r["language"]][r["query"] == "preference"]:
            raise ValueError(f"Unmatched endpoint {ending}")
        if (
            tok.decode(ids[: p["visibility"] + 1])
            != prefix + text[: r["spans"]["visibility"][1]]
        ):
            raise ValueError("Predicate misaligned")
    return sites


def prepare(tok):
    tok.chat_template = CHAT
    dev = dev_rows()
    fits, sites = {}, {}
    allowed = [
        w["world_id"]
        for w in build_split(30, "fit")
        if len(w["variants"]["0"]["events"]) == 1
    ][:64]
    for lang in ab.LANGS:
        fits[lang] = training_panel(30, lang, ["observer"])[2]
        require_fit([r["world_id"] for r in fits[lang]], allowed)
        if [(r["world_id"], r["visible"]) for r in fits[lang]] != list(
            product(allowed, [False, True])
        ):
            raise ValueError("Unexpected fit order")
        sites[lang] = encode(tok, fits[lang])
        data = dev[lang]
        if (
            encode(tok, data) != sites[lang]
            or len({r["render_id"] for r in data}) != 672
        ):
            raise ValueError("Development alignment changed")
        for pair in batched(data, 2 * len(QUESTIONS)):
            for batch in batched(pair, len(QUESTIONS)):
                if (
                    len(
                        {
                            tuple(r["ids"][: r["positions"]["event_end"] + 1])
                            for r in batch[:-1]
                        }
                    )
                    != 1
                ):
                    raise ValueError("Query affected story")
            for a, b in zip(
                pair[: len(QUESTIONS)], pair[len(QUESTIONS) :], strict=True
            ):
                if (
                    a["world_id"] != b["world_id"]
                    or a["query"] != b["query"]
                    or (a["gold"] != b["gold"])
                    != (a["query"] in ("observer", "visibility", "preference"))
                ):
                    raise ValueError("Incorrect pair")
    return fits, dev, sites


def fit(net, tok, fits, sites, seed):
    pairs = {}
    for lang, rows in fits.items():
        activations = []
        for batch in batched(rows, 24):
            with cache.capture(net, batch, [LAYER], sites[lang]) as captured:
                net(**model.inputs(batch, tok, net.device), logits_to_keep=1)
            activations.append(captured[0].cpu())
        pairs[lang] = torch.cat(activations).unflatten(0, (64, 2))
    return {
        l: ab.fit_foreign(l, {s: x for s, x in pairs.items() if s != l}, seed)
        for l in ab.LANGS
    }


def trial(net, tok, rows, sites, state, arm):
    lang = rows[0]["language"]
    donor = ab.permutation(len(rows), len(QUESTIONS), bool(rows[0]["cluster"] % 2))
    donor_gpu = donor.to(net.device)
    ix = torch.arange(len(rows), device=net.device)[:, None]
    col = torch.tensor([model.positions(rows, s) for s in sites], device=net.device).T
    records = {}

    def hook(module, inputs, out):
        h = out[0] if isinstance(out, tuple) else out
        x = h[ix, col]
        y, before, want, mid, after, dose = ab.intervene(x, lang, state, arm, donor_gpu)
        records.update(
            before=before,
            requested=want,
            disrupted=mid,
            after=after,
            dose=dose,
            applied_norm=(y.float() - x.float()).norm(dim=-1),
        )
        if arm == "clean":
            return out
        result = h.clone()
        result[ix, col] = y
        return (result, *out[1:]) if isinstance(out, tuple) else result

    handle = net.model.layers[LAYER].register_forward_hook(hook)
    try:
        logits = net(**model.inputs(rows, tok, net.device), logits_to_keep=1).logits[
            :, -1
        ]
    finally:
        handle.remove()
    if not records or not torch.isfinite(logits).all():
        raise ValueError("Missing intervention or nonfinite logits")
    stats = {k: v.tolist() for k, v in records.items()}
    for i, (r, p) in enumerate(zip(rows, score.score(rows, logits), strict=True)):
        other = rows[donor[i].item()]
        yield {
            **{
                k: r[k]
                for k in (
                    "world_id",
                    "render_id",
                    "language",
                    "query",
                    "cluster",
                    "visible",
                    "codes",
                    "gold",
                    "prompt_checksum",
                    "code_ids",
                )
            },
            "arm": arm,
            "shuffle_from": other["render_id"] if arm.startswith("shuffle") else None,
            **p,
            **{k: v[i] for k, v in stats.items()},
        }


def verify_batch(rows, data):
    if [(r["render_id"], r["arm"]) for r in data] != [
        (r["render_id"], a) for a, r in product(ab.ARMS, rows)
    ]:
        raise ValueError("Missing, duplicate or reordered trial")
    clean = data[: len(rows)]
    for i, record in enumerate(data):
        j = i % len(rows)
        if (
            record["prompt_checksum"] != rows[j]["prompt_checksum"]
            or record["before"] != clean[j]["before"]
        ):
            raise ValueError("Changed inputs or batch alignment")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=30, help="Random sham seed")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    tok = model.tokenizer(cfg)
    fits, dev, sites = prepare(tok)
    manifest = {
        "seed": args.seed,
        "fit_seed": 30,
        "dev_seed": 31,
        "config": cfg,
        "model": model.source(cfg),
        "layer": LAYER,
        "sites": sites,
        "batch": 24,
        "wrapper": CHAT,
        "arms": list(ab.ARMS),
        "questions": list(QUESTIONS),
        "sources": {l: [s for s in ab.LANGS if s != l] for l in ab.LANGS},
        "fits": digest(fits),
        "dev": digest(dev),
        "files": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                Path(calibration.__file__),
                *[
                    Path(model.__file__).parent / (module + ".py")
                    for module in (
                        "ablation",
                        "model",
                        "render",
                        "cache",
                        "clause",
                        "score",
                        "splits",
                        "world",
                        "selective",
                    )
                ],
            ]
        },
    }
    print(
        "Validated",
        sum(map(len, fits.values())),
        sum(map(len, dev.values())),
        digest(manifest),
        flush=True,
    )
    if args.validate:
        return
    out = args.out
    check_run(out, manifest, args.resume)
    if (out / "status.json").exists():
        raise ValueError("Completed run already exists")
    if not (out / "environment.json").exists():
        preflight(out)
    cache.save(out / "panels.json", {"fits": fits, "dev": dev})
    started = time.perf_counter()
    net = model.load(cfg)
    hooks = tuple(net.model.layers[LAYER]._forward_hooks)
    path = out / "axes.pt"
    if not path.exists():
        cache.atomic(path, fit(net, tok, fits, sites, args.seed))
    axes = torch.load(path, map_location=net.device, weights_only=True)
    print("Loaded axes", flush=True)
    shards = []
    tokens = 0
    seconds = time.perf_counter()
    for lang, rows in dev.items():
        for i, batch in enumerate(batched(rows, 24)):
            path = out / f"{lang}-{i:02}.json"
            if path.exists():
                data = json.loads(path.read_text())
                verify_batch(batch, data)
                shards.extend(data)
                continue
            data = [
                r
                for arm in ab.ARMS
                for r in trial(net, tok, batch, sites[lang], axes[lang], arm)
            ]
            verify_batch(batch, data)
            cache.save(path, data)
            shards.extend(data)
            tokens += sum(r["tokens"] for r in batch) * len(ab.ARMS)
            if i % 7 == 6:
                print(
                    lang,
                    i + 1,
                    "/28",
                    round(time.perf_counter() - started, 1),
                    flush=True,
                )
    if tuple(net.model.layers[LAYER]._forward_hooks) != hooks:
        raise ValueError("Stale intervention")
    table = pd.DataFrame(shards)
    tmp = out / "interventions.tmp"
    table.to_parquet(tmp, index=False)
    tmp.replace(out / "interventions.parquet")
    cache.save(
        out / "status.json",
        {
            "manifest": digest(manifest),
            "complete": True,
            "passed": None,
            "trial_count": len(table),
            "seconds": time.perf_counter() - started,
            "new_dev_tokens": tokens,
            "dev_tokens_per_second": tokens / (time.perf_counter() - seconds),
            "allocated": torch.cuda.max_memory_allocated(),
            "reserved": torch.cuda.max_memory_reserved(),
            "analysis": "Run experiments.qwen_ablation_report for diagnostic screens.",
        },
    )


if __name__ == "__main__":
    main()
