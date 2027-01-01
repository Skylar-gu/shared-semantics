"""Measure the two complementary parts of the archived visibility edit."""

import argparse
import hashlib
from itertools import batched
from pathlib import Path

import torch

from experiments import preference_edit as pe
from scripts.audit_negation import read
from shared_computation import cache, model
from shared_computation.cli import check_run, digest, preflight


def parts(v):
    x = v["seeing"]
    n = v["negation"]
    edits = {k: v[k] for k in ("clean", "seeing", "minus_mean", "angle_control")}
    edits["parallel"] = x - v["minus_mean"]
    edits["complement"] = x - v["angle_control"]
    torch.testing.assert_close(
        edits["parallel"], n * ((n * x).sum() / n.square().sum())
    )
    for first, second in [("minus_mean", "parallel"), ("angle_control", "complement")]:
        a, b = edits[first], edits[second]
        torch.testing.assert_close(a + b, x)
        assert abs(float((a * b).sum() / (a.norm() * b.norm()))) < 1e-5
    torch.testing.assert_close(edits["parallel"].norm(), edits["complement"].norm())
    return edits


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, default=Path("runs/negation-v1"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    parent = args.parent
    m = read(parent / "manifest.json")
    dev = read(parent / "panels.json")["dev"]
    assert (
        digest(dev) == m["dev"]
        and digest(m) == read(parent / "status.json")["manifest"]
    )
    assert m["model"] == model.source(m["config"]) and m["batch"] == 32
    vectors = {
        l: parts(
            torch.load(
                parent / f"{l}-vectors.pt", map_location="cpu", weights_only=True
            )
        )
        for l in dev
    }
    files = [
        Path(__file__),
        Path(pe.__file__),
        *[parent / f"{l}-vectors.pt" for l in dev],
    ]
    manifest = {
        "parent": digest(m),
        "dev": digest(dev),
        "hashes": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }
    out = args.out
    check_run(out, manifest, args.resume)
    assert not (out / "status.json").exists()
    if not (out / "environment.json").exists():
        preflight(out)
    tok = model.tokenizer(m["config"])
    net = model.load(m["config"])
    total = 0
    for l, rows in dev.items():
        edits = {k: x.to(net.device) for k, x in vectors[l].items()}
        cache.atomic(out / f"{l}-vectors.pt", vectors[l])
        for i, batch in enumerate(batched(rows, 32)):
            path = out / f"{l}-{i:02}.json"
            if not path.exists():
                cache.save(path, list(pe.trial(net, tok, batch, m["sites"][l], edits)))
            data = read(path)
            assert [(r["render_id"], r["arm"]) for r in data] == [
                (r["render_id"], k) for k in edits for r in batch
            ]
            total += len(data)
            if (i + 1) % 7 == 0:
                print(l, i + 1, "/14", flush=True)
    cache.save(
        out / "status.json",
        {"rows": total, "complete": True, "manifest": digest(manifest)},
    )


if __name__ == "__main__":
    main()
