"""Fresh two-witness behavior, activation capture and paired prefix localization."""

import argparse
import hashlib
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from experiments import apertus, apertus_gain, part2_stories, proposal
from shared_computation import cache, model
from shared_computation.cli import check_run, digest, preflight
from shared_computation.score import score

LAYERS = list(range(3, 32, 4))
SITES = ("clause", "changed", "end")
WITNESS = ("observer", "other")
CONTROLS = ("physical", "mover", "unrelated")


def scan_world(row):
    i = int(row["world_id"][-3:])
    return (i // 2) % 4 == (i // 8) % 4


def prepare(tok, split):
    stories = list(part2_stories.episodes(split))
    rows = [
        r
        for r in part2_stories.prompts(stories)
        if split != "fit" or r["query"] in WITNESS
    ]
    rows.sort(
        key=lambda r: (
            r["language"],
            r["query"],
            not scan_world(r),
            r["world_id"],
            r["last"],
            r["visible"],
        )
    )
    stories_by_id = {s["story_id"]: s for s in stories}
    enc = tok(
        [s["text"] for s in stories],
        add_special_tokens=True,
        return_offsets_mapping=True,
    )
    for s, ids, offsets in zip(stories, enc.input_ids, enc.offset_mapping, strict=True):
        start, end = s["spans"]["clause"]
        left = min(k for k, (a, b) in enumerate(offsets) if a < end and b > start)
        s.update(prefix=ids, left=left)
    proposal.encode(tok, rows)
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        s, t = [stories_by_id[r["story_id"]] for r in (a, b)]
        if (
            a["visible"]
            or not b["visible"]
            or a["query"] != b["query"]
            or a["world_id"] != b["world_id"]
            or a["last"] != b["last"]
            or len(s["prefix"]) != len(t["prefix"])
            or s["left"] != t["left"]
            or (a["gold"] != b["gold"]) != (a["query"] in WITNESS)
        ):
            raise ValueError("Invalid pairing")
        n = len(s["prefix"])
        if (
            a["ids"][:n] != s["prefix"]
            or b["ids"][:n] != t["prefix"]
            or a["ids"][n:] != b["ids"][n:]
        ):
            raise ValueError("Changed query or prefix")
        left = s["left"]
        width = len(a["ids"])
        changed = [
            k - width
            for k, (x, y) in enumerate(zip(a["ids"], b["ids"], strict=True))
            if x != y
        ]
        if not changed or min(changed) < left - width or max(changed) >= n - width:
            raise ValueError("Nonlocal swap")
        for r in (a, b):
            r["positions"] = {
                "clause": list(range(left - width, n - width)),
                "changed": changed,
                "end": [n - width - 1],
            }
    return rows


def position_index(batch, site, device):
    row, cols = [], []
    for i, r in enumerate(batch):
        p = r["positions"][site]
        if p != batch[i ^ 1]["positions"][site] or max(p) >= -1:
            raise ValueError("Bad patch coordinates")
        row.extend([i] * len(p))
        cols.extend(p)
    return torch.tensor(row, device=device), torch.tensor(cols, device=device)


def swap_positions(h, idx, noise=None):
    rows, cols = idx
    old = h[rows, cols]
    other = h[rows ^ 1, cols]
    if noise is None:
        h[rows, cols] = other
    else:
        delta = other.float() - old.float()
        h[rows, cols] = (
            old.float()
            + torch.nn.functional.normalize(noise, dim=-1)
            * delta.norm(dim=-1, keepdim=True)
        ).to(h.dtype)


def forward(net, tok, batch, layer, site, sham, read):
    device = net.device
    features = []
    with ExitStack() as stack:
        if read:
            pos = [r["positions"]["end"][0] for r in batch]

            def collect(module, args, output):
                h = output[0] if isinstance(output, tuple) else output
                features.append(
                    torch.stack([h[list(range(len(batch))), pos], h[:, -1]], dim=1)
                )

            for j in LAYERS:
                stack.callback(
                    net.model.layers[j].register_forward_hook(collect).remove
                )
        if layer is not None:
            idx = position_index(batch, site, device)
            noise = None
            if sham:
                # A position-specific direction, fixed across the five questions.
                draws = {}
                parts = []
                for r in batch:
                    seed = int(
                        hashlib.sha256(r["story_id"].encode()).hexdigest()[:8], 16
                    )
                    if seed not in draws:
                        draws[seed] = torch.randn(
                            len(r["positions"][site]),
                            net.config.hidden_size,
                            generator=torch.Generator().manual_seed(seed),
                        )
                    parts.append(draws[seed])
                noise = torch.cat(parts).to(device)

            def edit(module, args, output):
                h = output[0] if isinstance(output, tuple) else output
                swap_positions(h, idx, noise)

            stack.callback(net.model.layers[layer].register_forward_hook(edit).remove)
        logits = net(**model.inputs(batch, tok, device), logits_to_keep=1).logits[:, -1]
    return score(batch, logits), torch.stack(features, dim=1).cpu() if read else None


def run(net, tok, rows, out, name, layer=None, site=None, sham=False, capture=False):
    path = out / f"{name}.parquet"
    feat_path = out / f"{name}-read.pt"
    if not path.exists():
        records = []
        saved = []
        chunks = []
        for i in range(0, len(rows), 48):
            batch = rows[i : i + 48]
            read = capture and any(r["query"] in WITNESS for r in batch)
            scored, x = forward(net, tok, batch, layer, site, sham, read)
            if read:
                keep = [j for j, r in enumerate(batch) if r["query"] in WITNESS]
                chunks.append(x[keep])
                saved.extend(
                    [{k: v for k, v in batch[j].items() if k != "ids"} for j in keep]
                )
            for r, s in zip(batch, scored, strict=True):
                records.append(
                    {
                        **{
                            k: r[k]
                            for k in (
                                "world_id",
                                "render_id",
                                "language",
                                "last",
                                "visible",
                                "query",
                                "gold",
                                "story_id",
                                "prompt_checksum",
                            )
                        },
                        **s,
                        "top_correct": s["top"]
                        == r["code_ids"][r["codes"].index(r["gold"])],
                        "span": len(r["positions"][site]) if site else 0,
                        "scan": scan_world(r),
                    }
                )
        if capture:
            cache.atomic(
                feat_path,
                {"features": torch.cat(chunks), "layers": LAYERS, "records": saved},
            )
        pd.DataFrame(records).to_parquet(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").replace(path)
    frame = pd.read_parquet(path)
    if frame.render_id.tolist() != [r["render_id"] for r in rows] or (
        capture and not feat_path.exists()
    ):
        raise ValueError("Changed shard")
    return frame


def behavior(g):
    counts = []
    for (lang, q), d in g.groupby(["language", "query"]):
        paired = d.groupby(["world_id", "last"]).correct
        if not paired.size().eq(2).all():
            raise ValueError("Missing partner")
        both = paired.all()
        counts.append(
            {
                "language": lang,
                "query": q,
                "correct": d.correct.sum(),
                "n": len(d),
                "pairs": len(both),
                "both": both.sum(),
                "all_orders": both.groupby(level=0).all().sum(),
                "positive_last": both.xs(True, level=1).sum(),
                "negative_last": both.xs(False, level=1).sum(),
                "outside": d.outside.mean(),
                "top": d.top_correct.sum(),
                "ties": d.margin.eq(0).sum(),
            }
        )
    return pd.DataFrame(counts)


def compare(original, changed):
    base = original.set_index("render_id").loc[changed.render_id]
    alt = changed.set_index("render_id")
    if not alt.index.is_unique or not base.gold.equals(alt.gold):
        raise ValueError("Misaligned prompts")
    mask = base["query"].isin(WITNESS)
    stay = alt.pred.eq(base.pred)
    eligible = (
        base.correct.groupby([base.world_id, base["query"], base["last"]]).transform(
            "all"
        )
        & mask
    )
    win = alt.margin.lt(0)
    result = {
        "eligible": int(eligible.sum()),
        "wins": int((eligible & win).sum()),
        "all_wins": int((mask & win).sum()),
        "n": int(mask.sum()),
        "ties": int((eligible & alt.margin.eq(0)).sum()),
        "mean_span": float(alt.span.mean()),
        "delta": float((base.margin - alt.margin)[mask].mean()),
    }
    for q in WITNESS:
        m = eligible & base["query"].eq(q)
        result[q + "_wins"] = int((m & win).sum())
        result[q + "_eligible"] = int(m.sum())
    if not mask.all():
        ctrl = stay[~mask].groupby(base.story_id).all()
        desired = win[mask].groupby(base.story_id).all()
        both = eligible[mask].groupby(base.story_id).all()
        result.update(
            controls=len(ctrl),
            joint_eligible=int(both.sum()),
            joint=int((ctrl & desired & both).sum()),
        )
        for q in CONTROLS:
            idx = base["query"].eq(q)
            result[q] = int(stay[idx].sum())
            result[q + "_correct"] = int(alt.correct[idx].sum())
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    tok = apertus.tokenizer()
    panels = {s: prepare(tok, s) for s in part2_stories.SPLITS}
    print({s: len(rows) for s, rows in panels.items()}, flush=True)
    if args.validate:
        return
    out = args.out
    manifest = {
        "revision": apertus.REV,
        "layers": LAYERS,
        "sites": list(SITES),
        "panels": {s: digest(rows) for s, rows in panels.items()},
        "source": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__),
                Path(part2_stories.__file__),
                Path(apertus_gain.__file__),
                Path(proposal.__file__),
            )
        },
    }
    check_run(out, manifest, args.resume)
    if not (out / "environment.json").exists():
        preflight(out)
    apertus.verify_snapshot()
    net = apertus_gain.load_net()
    start = perf_counter()

    def report(msg):
        print(msg, round(perf_counter() - start, 1), flush=True)

    for split in ("fit", "localize"):
        clean = run(net, tok, panels[split], out, split, capture=True)
        cache.atomic(out / f"{split}-behavior.csv", behavior(clean).to_csv(index=False))
        report(split)
    subset = [r for r in panels["localize"] if scan_world(r) and r["query"] in WITNESS]
    if len(subset) != 576:
        raise ValueError("Incorrect localization size")
    # Repeat the scan baseline with exactly the same batch partition as all edits.
    ref = run(net, tok, subset, out, "scan-clean")
    summary = []
    for layer in LAYERS:
        for site in SITES:
            frame = run(net, tok, subset, out, f"scan-{layer}-{site}", layer, site)
            if layer == 31 and not ref.margin.equals(frame.margin):
                raise ValueError("Last-block prefix affected readout")
            for lang, g in frame.groupby("language"):
                summary.append(
                    {"layer": layer, "site": site, "language": lang, **compare(ref, g)}
                )
            cache.atomic(out / "scan.csv", pd.DataFrame(summary).to_csv(index=False))
        report(f"layer {layer}")
    selected = {}
    results = []
    for lang in ("en", "fr", "zh"):
        pool = [r for r in summary if r["language"] == lang and r["site"] != "clause"]
        best = max(pool, key=lambda r: (r["wins"], -r["mean_span"], -r["layer"]))
        layer, site = best["layer"], best["site"]
        selected[lang] = [layer, site]
        panel = [r for r in panels["dev"] if r["language"] == lang]
        clean = run(net, tok, panel, out, f"dev-{lang}-clean")
        for arm in ("paired", "random"):
            alt = run(
                net, tok, panel, out, f"dev-{lang}-{arm}", layer, site, arm == "random"
            )
            results.append(
                {
                    "language": lang,
                    "layer": layer,
                    "site": site,
                    "arm": arm,
                    **compare(clean, alt),
                }
            )
        report(f"development {lang}")
    dev = pd.concat(
        [pd.read_parquet(out / f"dev-{l}-clean.parquet") for l in selected],
        ignore_index=True,
    )
    b = behavior(dev)
    gates = {}
    for lang, g in b.groupby("language"):
        z = g.set_index("query")
        gates[lang] = bool(
            all(
                z.loc[q, "correct"] >= 0.8 * z.loc[q, "n"]
                for q in (*WITNESS, "physical")
            )
            and all(z.loc[q, "both"] >= 0.75 * z.loc[q, "pairs"] for q in WITNESS)
        )
    cache.atomic(out / "dev-behavior.csv", b.to_csv(index=False))
    cache.atomic(out / "dev-edits.csv", pd.DataFrame(results).to_csv(index=False))
    cache.save(
        out / "status.json",
        {
            "manifest": digest(manifest),
            "selected": selected,
            "clean_behavior_passed": gates,
            "passed": None,
            "seconds": perf_counter() - start,
            "peak": torch.cuda.max_memory_allocated(),
            "reason": "Exploratory same-episode name swaps only.",
        },
    )
    report("done")


if __name__ == "__main__":
    main()
