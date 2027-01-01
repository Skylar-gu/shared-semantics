"""Frozen Part 2 fit and localization readouts across Apertus pretraining.

Use --validate to verify the tokenizer, coordinates and fit numerics on CPU.
The full run writes no activations. Each row of predictions.npy corresponds
to one row of readouts.csv. Read its first n entries in the order of the
matching language in panel.parquet, restricting to role A unless scope=both.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.kernel_ridge import KernelRidge
from threadpoolctl import threadpool_limits
from transformers import AutoModelForCausalLM

from experiments import (
    apertus,
    part2,
    part2_read,
    part2_stories,
    proposal,
    stage_early,
    stage_grid,
)
from shared_computation import cache, model
from shared_computation.cli import check_run, digest, preflight
from shared_computation.probes import kernel
from shared_computation.score import score

SITES = ("first_predicate", "first_sentence", "story", "name", "query")
LAYERS = tuple(range(32))
SPLITS = ("fit", "localize")
AGES = {"15000": apertus.REV, "210": stage_early.REV, **stage_grid.REVISIONS}
BATCH = 48
ALPHA = 0.1
REF = Path("runs/part2-15t")


def coordinates(tok, rows):
    """Use actual token ends, with no text from later positions in baselines."""
    encoded = tok(
        [r["text"] for r in rows], add_special_tokens=True, return_offsets_mapping=True
    )
    records = []
    for r, ids, offsets in zip(
        rows, encoded.input_ids, encoded.offset_mapping, strict=True
    ):
        if ids != r["ids"]:
            raise ValueError("Tokenization mismatch")
        text, spans, lang = r["text"], r["spans"], r["language"]
        first = min(spans["target"], spans["other"])
        predicate = proposal.CUES[lang][0][int(not r["last"])]
        predicate_end = text.index(predicate, *first) + len(predicate)
        story_end = len(r["story"])
        name = r["agents"][part2.WITNESS.index(r["query"])]
        name_end = text.index(name, story_end) + len(name)
        ends = [predicate_end, first[1], story_end, name_end, len(text)]
        points = [
            max(i for i, (a, b) in enumerate(offsets) if a < end <= b) for end in ends
        ]
        if (
            points != sorted(set(points))
            or points[2] - len(ids) != r["positions"]["end"][0]
            or points[-1] != len(ids) - 1
        ):
            raise ValueError("Nonmonotone or inconsistent coordinates")
        record = {"render_id": r["render_id"]}
        for site, i, end in zip(SITES, points, ends, strict=True):
            record[site + "_tokens"] = i + 1
            record[site + "_chars"] = offsets[i][1]
            record[site + "_spill"] = offsets[i][1] - end
        records.append(record)
    return pd.DataFrame(records)


def prepare(tok):
    anchor = json.loads((REF / "manifest.json").read_text())
    panels = {split: part2.prepare(tok, split) for split in SPLITS}
    hashes = {s: digest(rows) for s, rows in panels.items()}
    if (
        hashes != {s: anchor["panels"][s] for s in SPLITS}
        or anchor["revision"] != apertus.REV
    ):
        raise ValueError("Changed Part 2 prompts")
    tables = []
    for split, rows in panels.items():
        witnesses = [r for r in rows if r["query"] in part2.WITNESS]
        table = part2_read.metadata(witnesses, split)
        coords = coordinates(tok, witnesses)
        for col in ("story_tokens", "query_tokens"):
            if not table[col].equals(coords[col]):
                raise ValueError("Changed Part 2 positions")
        table = table.drop(columns=["story_tokens", "query_tokens"]).merge(
            coords, on="render_id", sort=False, validate="1:1"
        )
        if table.render_id.tolist() != [r["render_id"] for r in witnesses]:
            raise ValueError("Changed read order")
        tables.append(table)
    table = pd.concat(tables, ignore_index=True)
    print(
        "Panel",
        hashes,
        "max spill",
        table.filter(like="_spill").max().to_dict(),
        flush=True,
    )
    return panels, table, hashes


def collect(net, tok, panels, table, out):
    x = torch.empty(
        (len(LAYERS), len(SITES), len(table), net.config.hidden_size),
        device=net.device,
        dtype=torch.bfloat16,
    )
    locations = table[[s + "_tokens" for s in SITES]].to_numpy() - 1
    n = 0
    for split, rows in panels.items():
        records = []
        for i in range(0, len(rows), BATCH):
            batch = rows[i : i + BATCH]
            if len(batch) != BATCH or len({r["query"] for r in batch}) != 1:
                raise ValueError("Changed batch boundaries")
            inputs = model.inputs(batch, tok, net.device)
            if batch[0]["query"] in part2.WITNESS:
                capture_rows = [
                    {
                        "ids": r["ids"],
                        "positions": dict(zip(SITES, points, strict=True)),
                    }
                    for r, points in zip(batch, locations[n : n + BATCH], strict=True)
                ]
                with cache.capture(net, capture_rows, LAYERS, SITES) as h:
                    logits = net(**inputs, logits_to_keep=1).logits[:, -1]
                if len(h) != len(LAYERS) or h[0].dtype != x.dtype:
                    raise ValueError("Unexpected decoder outputs")
                x[:, :, n : n + BATCH].copy_(torch.stack(h).transpose(1, 2))
                n += BATCH
                del h
            else:
                logits = net(**inputs, logits_to_keep=1).logits[:, -1]
            for r, s in zip(batch, score(batch, logits), strict=True):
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
                    }
                )
        frame = pd.DataFrame(records)
        if not np.isfinite(frame.margin).all():
            raise ValueError("Nonfinite logits")
        frame.to_parquet(out / f"{split}.parquet", index=False)
        b = part2.behavior(frame)
        b["n_changed"] = b.pairs.where(b["query"].isin(part2.WITNESS), 0)
        b.to_csv(out / f"{split}-behavior.csv", index=False)
        print(split, len(frame), flush=True)
    if n != len(table):
        raise ValueError("Missing activations")
    return x


def ridge(x, n, y):
    # Rows 0:n are the only fit rows. Center and scale using them alone.
    z = x - x[:n].mean(0)
    scale = z[:n].square().sum(1).mean().clamp_min(1e-12)
    gram = ((z @ z[:n].T) / scale).double()
    fit = gram[:n].clone()
    fit.diagonal().add_(ALPHA)
    return gram[n:] @ torch.linalg.solve(fit, y)


def baselines(rows, n, site):
    text = pd.Series(
        [r[:i] for r, i in zip(rows.text, rows[site + "_chars"], strict=True)]
    )
    yield "majority", None
    yield "character_length", text.str.len().to_numpy(dtype=float)[:, None]
    yield "token_length", rows[site + "_tokens"].to_numpy(dtype=float)[:, None]
    for analyzer in ["char", "word"]:
        vec = CountVectorizer(
            analyzer=analyzer,
            token_pattern=r"[一-鿿]|[A-Za-zÀ-ÿ]+" if analyzer == "word" else None,
        )
        vec.fit(text.iloc[:n])
        yield "bag_of_" + analyzer, vec.transform(text).toarray().astype(float)


def readouts(table, x, layers=LAYERS, sites=SITES):
    summary, predictions = [], []
    languages = list(part2_stories.NAMES)
    ordered = table.sort_values(["split", "language", *part2_read.PANEL])
    for site in sites:
        pooled = site in ("name", "query")
        for both in [False, True] if pooled else [False]:
            labels = ["access", "belief"] + (
                ["asked_a"] if both else [] if pooled else ["last"]
            )
            subset = ordered if both else ordered[ordered.role == "A"]
            test = subset[subset.split == "localize"]
            for source in languages:
                fit = subset[(subset.language == source) & (subset.split == "fit")]
                n = len(fit)
                rows = pd.concat([fit, test])
                truth = rows[labels].to_numpy(dtype=np.int64)
                if n != (768 if both else 384) or not (truth[:n].sum(0) * 2 == n).all():
                    raise ValueError("Wrong fit panel")
                y = np.eye(2)[truth[:n]].reshape(n, -1)
                perm = np.random.default_rng(part2_read.SEED).permutation(n)
                targets = torch.tensor(np.hstack([y, y[perm]]), device=x.device)
                indices = torch.tensor(rows.index.to_numpy(), device=x.device)
                groups = []
                for target in languages:
                    m = (test.language == target).to_numpy()
                    if both:
                        groups.append((target, "both", m))
                    groups.append(
                        (
                            target,
                            "A_matched" if pooled and not both else "A",
                            m & (test.role == "A").to_numpy(),
                        )
                    )

                def log(
                    pred,
                    method,
                    layer=-1,
                    *,
                    groups=groups,
                    labels=labels,
                    source=source,
                    site=site,
                    n=n,
                    truth=truth,
                ):
                    for target, scope, m in groups:
                        for j, label in enumerate(labels):
                            if scope == "A" and label == "asked_a":
                                continue
                            p = pred[m, j]
                            summary.append(
                                dict(
                                    source=source,
                                    target=target,
                                    site=site,
                                    scope=scope,
                                    label=label,
                                    layer=layer,
                                    method=method,
                                    n_fit=n,
                                    seed=part2_read.SEED,
                                    **part2_read.metrics(truth[n:][m, j], p),
                                )
                            )
                            predictions.append(p.astype(np.uint8))

                for method, features in baselines(rows, n, site):
                    if features is None:
                        pred = np.zeros_like(truth[n:])
                    else:
                        gram = kernel(features, np.arange(n))
                        solve = KernelRidge(kernel="precomputed", alpha=ALPHA).fit(
                            gram[:n], y
                        )
                        pred = (
                            solve.predict(gram[n:])
                            .reshape(len(test), len(labels), 2)
                            .argmax(-1)
                        )
                    log(pred, method)
                for layer in layers:
                    z = x[layer, SITES.index(site)].index_select(0, indices).float()
                    scores = ridge(z, n, targets)
                    if not torch.isfinite(scores).all():
                        raise ValueError("Nonfinite scores")
                    pred = (
                        scores.reshape(len(test), 2, len(labels), 2)
                        .argmax(-1)
                        .cpu()
                        .numpy()
                    )
                    log(pred[:, 0], "activation", layer)
                    log(pred[:, 1], "shuffled", layer)
            print(site, "both" if both else "A", len(summary), flush=True)
    packed = np.full((len(summary), 768), 255, dtype=np.uint8)
    for i, p in enumerate(predictions):
        packed[i, : len(p)] = p
    return pd.DataFrame(summary), packed


def compare_anchor(result, layers):
    keys = ["source", "target", "site", "scope", "label", "layer", "method"]
    ref = pd.read_csv("reports/evidence/part2/readouts.csv")
    ref = ref[ref.layer.isin([-1, *layers])]
    compare = ref.merge(
        result, on=keys, how="left", validate="1:1", suffixes=("_reference", "")
    )
    if compare.n.isna().any() or not (compare.n == compare.n_reference).all():
        raise ValueError("Missing anchor readouts")
    diff = (compare.n_correct - compare.n_correct_reference).abs()
    print(
        "15T reference",
        len(diff),
        "different counts",
        int(diff.ne(0).sum()),
        "max",
        diff.max(),
        flush=True,
    )
    return compare


def checkpoint(age):
    if age in ("15000", "210"):
        mod = apertus if age == "15000" else stage_early
        mod.verify_snapshot()
        return mod.DEST, mod.tokenizer()
    stage_grid.verify_snapshot(age)
    return stage_grid.DEST, stage_grid.tokenizer(age)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--age", choices=AGES, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    age, out = args.age, args.out
    if not args.validate and out is None:
        parser.error("--out required for scoring")
    start = perf_counter()
    dest, tok = checkpoint(age)
    panels, table, hashes = prepare(tok)
    if args.validate:
        rng = np.random.default_rng(42)
        z = rng.normal(size=(64, 32))
        y = rng.normal(size=(48, 4))
        gram = kernel(z, np.arange(48))
        ref = (
            KernelRidge(kernel="precomputed", alpha=ALPHA)
            .fit(gram[:48], y)
            .predict(gram[48:])
        )
        actual = ridge(torch.tensor(z).float(), 48, torch.tensor(y)).numpy()
        np.testing.assert_allclose(actual, ref, atol=2e-5, rtol=2e-5)
        print("Validated positions and ridge on CPU", flush=True)
        return
    torch.set_float32_matmul_precision("highest")
    manifest = {
        "age": age,
        "revision": AGES[age],
        "panels": hashes,
        "sites": list(SITES),
        "layers": list(LAYERS),
        "batch": BATCH,
        "dtype": "bf16",
        "backend": "sdpa",
        "alpha": ALPHA,
        "source": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                *[
                    Path(m.__file__)
                    for m in [
                        part2,
                        part2_read,
                        part2_stories,
                        proposal,
                        stage_grid,
                        cache,
                        model,
                    ]
                ],
            ]
        },
    }
    check_run(out, manifest, False)
    preflight(out)
    net = (
        AutoModelForCausalLM.from_pretrained(
            dest,
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="sdpa",
        )
        .eval()
        .requires_grad_(False)
    )
    x = collect(net, tok, panels, table, out)
    del net
    panel = table[table.split == "localize"].sort_values(
        ["language", *part2_read.PANEL]
    )
    panel.drop(columns=["spans"]).to_parquet(out / "panel.parquet", index=False)
    result, pred = readouts(table, x)
    result.to_csv(out / "readouts.csv", index=False)
    np.save(out / "predictions.npy", pred, allow_pickle=False)
    if age == "15000":
        compare_anchor(result, part2_read.LAYERS).to_csv(
            out / "anchor-check.csv", index=False
        )
        for split in SPLITS:
            frame = pd.read_parquet(out / f"{split}.parquet")
            anchor = pd.read_parquet(REF / f"{split}.parquet")
            if not frame.render_id.equals(anchor.render_id) or not frame.margin.equals(
                anchor.margin
            ):
                raise ValueError("15T behavioral replication mismatch")
    cache.save(
        out / "status.json",
        {
            "manifest": digest(manifest),
            "seconds": perf_counter() - start,
            "peak": torch.cuda.max_memory_allocated(),
            "scores": len(result),
            "passed": None,
        },
    )
    print("done", len(result), round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
