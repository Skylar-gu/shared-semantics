"""Compare true mapped swaps with held-coordinate and map controls at block 7."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM

from experiments import apertus_transfer as t
from experiments import regular_report as report
from shared_computation import cache
from shared_computation.cli import check_run, digest, preflight

SEEDS = (31, 32, 33)


def shuffled_pairs(n, seed):
    if n < 2 or n % 2:
        raise ValueError("Need an even number of map histories")
    rng = np.random.default_rng(seed)
    ids = np.arange(n)
    perm = rng.permutation(n)
    while np.any(perm == ids):
        perm = rng.permutation(n)
    flip = rng.permutation(n) % 2
    return (2 * perm[:, None] + (flip[:, None] ^ np.arange(2))).ravel()


def fixed_change(x):
    if x.shape != (192, 4) or not torch.isfinite(x).all():
        raise ValueError("Unexpected map coordinates")
    return (x[1::2] - x[::2]).mean(0)


def shifted(before, visible, vector):
    sign = 1 - 2 * torch.as_tensor(visible, device=before.device, dtype=before.dtype)
    return before + sign[:, None] * vector


def fixed_forward(net, tok, rows, axis, vector):
    # Apply the same signed displacement to every query even if BF16 prefixes differ.
    records = []
    for i in range(0, len(rows), 32):
        batch = rows[i : i + 32]
        idx = t.apertus_clause.indices(batch, net.device)
        saved = []
        visible = [r["visible"] for r in batch]

        def edit(module, args, out, idx=idx, saved=saved, visible=visible):
            h = out[0] if isinstance(out, tuple) else out
            orig = h[idx]
            before = t.project(orig, axis)
            request = shifted(before, visible, vector)
            h[idx] = t.apply_edit(orig, axis, request, "swap")
            norm = (h[idx].float() - orig.float()).flatten(1).norm(dim=1, keepdim=True)
            saved.extend(
                torch.cat([before, request, t.project(h[idx], axis), norm], 1).tolist()
            )

        with net.model.layers[t.BLOCK].register_forward_hook(edit):
            logits = net(
                **t.model.inputs(batch, tok, net.device), logits_to_keep=1
            ).logits[:, -1]
        for r, s, p in zip(batch, t.score(batch, logits), saved, strict=True):
            records.append(
                {
                    **{
                        k: r[k]
                        for k in (
                            "world_id",
                            "render_id",
                            "idx",
                            "visible",
                            "query",
                            "gold",
                            "physical",
                            "prompt_checksum",
                        )
                    },
                    **s,
                    "top_correct": s["top"]
                    == r["code_ids"][r["codes"].index(r["gold"])],
                    "before": p[:4],
                    "requested": p[4:8],
                    "after": p[8:12],
                    "norm": p[12],
                }
            )
    return pd.DataFrame(records)


def paths(age):
    base = Path(f"runs/transfer-{age}")
    swap = Path("runs/regular-transfer-11852") if age == 11852 else base
    return base, swap


def recount(age, out):
    base, swap = paths(age)
    _, panels = report.load_run(base)
    valid = np.ones(96, dtype=bool)
    for lang in t.LANGS:
        dm, _ = report.load_scores(
            base / f"check-{lang}-donors.parquet", panels[lang]["check_donor"], True
        )
        valid &= (dm > 0).all((1, 2))
    results = []
    for src, tgt in [t.LANGS, t.LANGS[::-1]]:
        rows = panels[tgt]["check"]
        clean = report.load_scores(base / f"check-{tgt}-local-clean.parquet", rows)
        behavior, eligible = report.behavior(clean, valid)
        refpath = swap / f"check-{src}-{tgt}-mapped-swap.parquet"
        ref = report.load_scores(refpath, rows)
        for arm in ["mapped", "fixed", *[f"shuffle-{s}" for s in SEEDS]]:
            path = out / f"{src}-{tgt}-{arm}.parquet"
            cur = report.load_scores(path, rows)
            if arm == "mapped":
                for col in ("render_id", "logits", "requested", "after"):
                    np.testing.assert_array_equal(
                        np.stack(pd.read_parquet(path)[col]),
                        np.stack(pd.read_parquet(refpath)[col]),
                    )
            stats, _ = report.arm_metrics(clean, cur, eligible, eligible)
            matches = ref[1][:, :, 0] == cur[1][:, :, 0]
            results.append(
                {
                    "age": age,
                    "source": src,
                    "target": tgt,
                    "arm": arm,
                    "paired": behavior["paired"],
                    **stats,
                    "matches": int(matches.sum()),
                    "eligible_matches": int((matches & eligible).sum()),
                }
            )
    return pd.DataFrame(results)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--age", type=int, choices=(11852, 15000), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recount", action="store_true")
    args = parser.parse_args()
    age, out = args.age, args.out
    if args.recount:
        data = recount(age, out)
        pd.testing.assert_frame_equal(data, pd.read_csv(out / "counts.csv"))
        print("Verified", len(data), "arms", age)
        return
    base, swap = paths(age)
    meta, panels = report.load_run(base)
    path, rev, tok = t.snapshot(str(age), True)
    if (
        rev != meta["revision"]
        or digest({l: t.prepare(tok, l) for l in t.LANGS}) != meta["panel_hash"]
    ):
        raise ValueError("Mismatched snapshot or prompts")
    files = [
        base / "coordinates.pt",
        base / "check-donors.pt",
        base / "status.json",
        swap / "status.json",
        Path(__file__),
        Path(t.__file__),
        Path(report.__file__),
    ]
    manifest = {
        "age": age,
        "revision": rev,
        "panel": meta["panel_hash"],
        "seeds": list(SEEDS),
        "hashes": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }
    check_run(out, manifest, False)
    preflight(out)
    start = perf_counter()
    net = (
        AutoModelForCausalLM.from_pretrained(
            path,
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
    state, donors = [
        torch.load(base / file, map_location=net.device, weights_only=True)
        for file in ("coordinates.pt", "check-donors.pt")
    ]
    for src, tgt in [t.LANGS, t.LANGS[::-1]]:
        rows = panels[tgt]["check"]
        x, y = state["map"][src], state["map"][tgt]
        axis = state["axes"][tgt]
        for seed in [None, *SEEDS]:
            mode = "mapped" if seed is None else f"shuffle-{seed}"
            target = y if seed is None else y[shuffled_pairs(96, seed)]
            d = t.rotate(x, target, donors[src][src])
            frame = t.forward(net, tok, rows, axis, d, "swap")
            t.save_frame(frame, out / f"{src}-{tgt}-{mode}.parquet")
            print(src, tgt, mode, flush=True)
        t.save_frame(
            fixed_forward(net, tok, rows, axis, fixed_change(y)),
            out / f"{src}-{tgt}-fixed.parquet",
        )
    counts = recount(age, out)
    counts.to_csv(out / "counts.csv", index=False)
    print(
        counts[
            ["source", "target", "arm", "eligible", "wins", "joint", "matches"]
        ].to_string(index=False)
    )
    cache.save(
        out / "status.json",
        {
            "complete": True,
            "manifest": digest(manifest),
            "seconds": perf_counter() - start,
            "peak": torch.cuda.max_memory_allocated(),
            "passed": None,
        },
    )


if __name__ == "__main__":
    main()
