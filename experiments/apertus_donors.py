"""Cross every recipient with all donors, holding selected gain and block fixed."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from experiments import apertus, apertus_gain, part2
from experiments import apertus_clause as clause
from shared_computation import cache
from shared_computation.cli import check_run, digest, preflight


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    base = Path("runs/one-clause")
    parent = json.loads((base / "manifest.json").read_text())
    status = json.loads((base / "status.json").read_text())
    tok = apertus.tokenizer()
    panels = {l: clause.prepare(tok, l) for l in ("en", "fr")}
    if (
        digest(parent) != status["manifest"]
        or digest(panels) != parent["panels"]
        or parent["revision"] != apertus.REV
    ):
        raise ValueError("Parent mismatch")
    for name, value in parent["sources"].items():
        if (
            hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            != value
        ):
            raise ValueError(name)
    manifest = {
        "parent": parent,
        "choices": status["selected"],
        "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "bases": {
            l: hashlib.sha256((base / f"{l}-basis.pt").read_bytes()).hexdigest()
            for l in panels
        },
    }
    out = args.out
    check_run(out, manifest, args.resume)
    if not (out / "environment.json").exists():
        preflight(out)
    apertus.verify_snapshot()
    net = apertus_gain.load_net()
    start = perf_counter()
    for lang, (_, _, questions) in panels.items():
        fixed = status["selected"][lang]
        layer, gain = fixed["layer"], fixed["gain"]
        i = part2.LAYERS.index(layer)
        basis = torch.load(
            base / f"{lang}-basis.pt", map_location="cpu", weights_only=True
        )
        axis = basis["axis"][i].to(net.device)
        proj = basis["donor"][:, i].to(net.device)
        qs = [r for r in questions if r["split"] == "check"]
        for arm in ("swap", "same"):
            for offset in range(16):
                path = out / f"{lang}-{arm}-{offset}.parquet"
                if not path.exists():
                    panel = [{**r, "idx": r["idx"] ^ offset} for r in qs]
                    result = clause.evaluate(
                        net, tok, panel, axis, proj, arm, gain, layer
                    )
                    result["offset"] = offset
                    result.to_parquet(path.with_suffix(".tmp"), index=False)
                    path.with_suffix(".tmp").replace(path)
                data = pd.read_parquet(path)
                if data.render_id.tolist() != [
                    r["render_id"] for r in qs
                ] or data.idx.tolist() != [r["idx"] ^ offset for r in qs]:
                    raise ValueError("Changed IDs")
                if offset == 0:
                    old = pd.read_parquet(
                        base / f"{lang}-check-{arm}-{gain}-{layer}.parquet"
                    )
                    if (
                        old.logits.map(tuple).tolist()
                        != data.logits.map(tuple).tolist()
                    ):
                        raise ValueError("Initial results changed")
            print(lang, arm, round(perf_counter() - start, 1), flush=True)
    cache.save(
        out / "status.json",
        {
            "manifest": digest(manifest),
            "seconds": perf_counter() - start,
            "peak": torch.cuda.max_memory_allocated(),
            "passed": None,
            "purpose": "donor sensitivity only",
        },
    )


if __name__ == "__main__":
    main()
