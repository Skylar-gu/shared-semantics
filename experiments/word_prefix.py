"""Diagnose the first-position artifact using identical isolated token IDs."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from experiments.word_pairs import FOCAL, MATCHES, capture
from shared_computation import cache, model
from shared_computation.cli import check_run, digest, preflight


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--words", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    tok = model.tokenizer(cfg)
    parent = json.loads((args.words / "manifest.json").read_text())
    prefix = tok.encode("\n", add_special_tokens=False)
    assert len(prefix) == 1
    inputs = {l: json.loads((args.words / f"{l}.json").read_text()) for l in FOCAL}
    assert digest(inputs) == parent["inputs"]
    manifest = {
        "parent": digest(parent),
        "prefix": prefix,
        "model": model.source(cfg),
        "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    check_run(args.out, manifest, False)
    preflight(args.out)
    net = model.load(cfg)
    lines = []
    groups = pd.read_csv(args.table / "words.csv")
    for lang in FOCAL:
        rows = inputs[lang][:30]
        lookup = net.get_input_embeddings()
        base = []
        for r in rows:
            assert r["world"] == "isolated" and len(r["ids"]) == r["n"]
            h = lookup(torch.tensor(r["ids"], device=net.device)).float()
            base.append(torch.stack([h.mean(0), F.normalize(h, dim=-1).mean(0), h[-1]]))
            r["ids"] = prefix + r["ids"]
            assert tok.decode(r["ids"]) == "\n" + r["word"]
        z = capture(net, tok, rows)
        a = torch.stack(base).cpu()
        cache.atomic(args.out / f"{lang}.pt", {"newline": z, "input": a})
        targets = groups.query("language==@lang and context=='isolated'")
        assert len(targets.query("kind=='random'")) == len(MATCHES)
        for condition, x in [("newline", z), ("input", a)]:
            bank = {r["word"]: v for r, v in zip(rows, x.double(), strict=True)}
            for record in targets.itertuples():
                if record.kind in ("delta", "unit_delta"):
                    y = (
                        F.normalize(x.double(), dim=-1)
                        if record.kind == "unit_delta"
                        else x.double()
                    )
                    u, v = y[0] - y[4], y[1] - y[5]
                else:
                    u, v = [bank[k] for k in record.pair.split(" / ")]
                raw, unit, last = F.cosine_similarity(u, v, dim=-1).tolist()
                lines.append(
                    {
                        "language": lang,
                        "kind": record.kind,
                        "condition": condition,
                        "pair": record.pair,
                        "cosine": raw,
                        "unit_tokens": unit,
                        "last": last,
                        "norm_a": u[0].norm().item(),
                        "norm_b": v[0].norm().item(),
                    }
                )
    df = pd.DataFrame(lines)
    df.to_csv(args.table / "prefix.csv", index=False)
    print(
        df.groupby(["language", "condition", "kind"])[["cosine", "unit_tokens"]]
        .mean()
        .round(4)
    )
    cache.save(
        args.out / "status.json",
        {"complete": True, "manifest": digest(manifest), "n": 90},
    )


if __name__ == "__main__":
    main()
