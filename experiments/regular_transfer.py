"""Supply translated states at ages qualifying with the ordinary mover question."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM

from experiments import apertus_transfer as t
from experiments import regular_report as report
from shared_computation import cache
from shared_computation.cli import check_run, digest, preflight


def plan(table):
    modes = []
    for mode in ("native", "mapped"):
        cross = table[(table.source != table.target) & (table.basis == mode)]
        if len(cross) != 4:
            raise ValueError("Need both splits and directions")
        if cross.required_locals.all() and not cross.measured.any():
            modes.append(mode)
    return modes


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--age", required=True, type=int)
    args = parser.parse_args()
    age = args.age
    parent = Path(f"runs/transfer-{age}")
    out = Path(f"runs/regular-transfer-{age}")
    meta, panels = report.load_run(parent)
    status = json.loads((parent / "status.json").read_text())
    out.mkdir(exist_ok=False)
    report.report([age], Path("runs"), out / "before")
    modes = plan(pd.read_csv(out / "before/regular-qualification.csv"))
    print("New modes", modes, flush=True)
    records = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            parent / "coordinates.pt",
            *[parent / f"{s}-donors.pt" for s in report.SPLITS],
        ]
    }
    manifest = {
        "age": age,
        "parent": status["manifest"],
        "revision": meta["revision"],
        "modes": modes,
        "records": records,
        "code": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__), Path(report.__file__), Path(t.__file__)]
        },
    }
    check_run(out / "provenance", manifest, False)
    started = time.perf_counter()
    if modes:
        path, rev, tok = t.snapshot(str(age), True)
        if (
            rev != meta["revision"]
            or digest({l: t.prepare(tok, l) for l in t.LANGS}) != meta["panel_hash"]
        ):
            raise ValueError("Changed inputs")
        while torch.cuda.mem_get_info()[0] < 23 * 1024**3:
            time.sleep(5)
        preflight(out)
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
        coords = torch.load(
            parent / "coordinates.pt", weights_only=True, map_location=net.device
        )
        for split in report.SPLITS:
            donors = torch.load(
                parent / f"{split}-donors.pt",
                weights_only=True,
                map_location=net.device,
            )
            for src, tgt in [t.LANGS, t.LANGS[::-1]]:
                rows = panels[tgt][split]
                base = pd.read_parquet(parent / f"{split}-{tgt}-local-clean.parquet")
                replay = t.forward(
                    net, tok, rows[:32], coords["axes"][tgt], donors[tgt][tgt], "clean"
                )
                if replay.margin.tolist() != base.margin[:32].tolist():
                    raise ValueError("Changed clean batches")
                for mode in modes:
                    tag = report.prefix(split, src, tgt, mode)
                    axis = coords["axes"]["en" if mode == "native" else tgt]
                    d = (
                        donors[src]["en"]
                        if mode == "native"
                        else t.rotate(
                            coords["map"][src], coords["map"][tgt], donors[src][src]
                        )
                    )
                    for arm in report.ARMS:
                        frame = t.forward(net, tok, rows, axis, d, arm)
                        if not frame.render_id.equals(base.render_id):
                            raise ValueError("Changed prompts")
                        t.save_frame(frame, out / f"{tag}-{arm}.parquet")
                    print(tag, flush=True)
    cache.save(
        out / "status.json",
        {
            "manifest": digest(manifest),
            "modes": modes,
            "parent": status["manifest"],
            "complete": True,
            "seconds": time.perf_counter() - started,
        },
    )
    report.report([age], Path("runs"), out / "after")


if __name__ == "__main__":
    main()
