"""Sensitivity of the observer result to matched random difference directions."""

import argparse
import hashlib
import json
from itertools import batched
from pathlib import Path

import torch

from experiments import preference_edit as pe
from shared_computation import cache, model, negation
from shared_computation.cli import check_run, digest, preflight

SEEDS = range(31, 39)
BASE = ("clean", "seeing", "minus_mean", "minus_mean_scaled")


def rotations(folder, lang):
    true = torch.load(
        folder / f"{lang}-vectors.pt", map_location="cpu", weights_only=True
    )
    data = torch.load(
        folder / f"{lang}-states.pt", map_location="cpu", weights_only=True
    )
    means = data.float().mean(1)
    edits = {k: true[k] for k in BASE}
    x = edits["seeing"]
    r = edits["minus_mean"]
    for seed in SEEDS:
        noise = negation.random_differences(means, seed).mean(0)
        rot = negation.matched_rotation(x, r, noise)
        edits[f"random_{seed}"] = negation.length_match(noise, x)
        edits[f"angle_{seed}"] = rot
        edits[f"scaled_{seed}"] = negation.length_match(rot, x)
        torch.testing.assert_close(rot.norm(), r.norm())
        torch.testing.assert_close((rot * x).sum(), (r * x).sum())
    return edits


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, default=Path("runs/negation-v1"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    parent = json.loads((args.parent / "manifest.json").read_text())
    dev = json.loads((args.parent / "panels.json").read_text())["dev"]
    assert (
        digest(dev) == parent["dev"]
        and model.source(parent["config"]) == parent["model"]
    )
    shifts = {l: rotations(args.parent, l) for l in dev}
    rows = {l: [r for r in data if r["query"] == "observer"] for l, data in dev.items()}
    files = [
        Path(__file__),
        Path(pe.__file__),
        Path(negation.__file__),
        *[args.parent / f"{l}-{k}.pt" for k in ["states", "vectors"] for l in dev],
    ]
    manifest = {
        "parent": digest(parent),
        "dev": digest(rows),
        "seeds": list(SEEDS),
        "batch": 28,
        "hashes": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }
    print("Validated", digest(manifest), flush=True)
    if args.validate:
        return
    assert (
        json.loads((args.parent / "status.json").read_text())["manifest"]
        == manifest["parent"]
    )
    out = args.out
    check_run(out, manifest, args.resume)
    assert not (out / "status.json").exists()
    if not (out / "environment.json").exists():
        preflight(out)
    tok = model.tokenizer(parent["config"])
    net = model.load(parent["config"])
    total = 0
    for l, data in rows.items():
        edits = {k: t.to(net.device) for k, t in shifts[l].items()}
        assert len(data) == 112
        cache.atomic(out / f"{l}-vectors.pt", shifts[l])
        for i, batch in enumerate(batched(data, 28)):
            path = out / f"{l}-{i:02}.json"
            if not path.exists():
                cache.save(
                    path, list(pe.trial(net, tok, batch, parent["sites"][l], edits))
                )
            records = json.loads(path.read_text())
            assert [(r["render_id"], r["arm"]) for r in records] == [
                (r["render_id"], k) for k in edits for r in batch
            ]
            total += len(records)
            print(l, i + 1, "/4", flush=True)
    cache.save(
        out / "status.json",
        {"complete": True, "manifest": digest(manifest), "rows": total},
    )


if __name__ == "__main__":
    main()
