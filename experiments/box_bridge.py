"""Original 96-history Apertus task on intermediate pretraining snapshots."""

import argparse
import hashlib
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import torch
from sklearn.kernel_ridge import KernelRidge
from transformers import AutoModelForCausalLM

from experiments import apertus, download_nemo, proposal, stage_grid
from shared_computation import cache, model
from shared_computation.cli import check_run, digest, preflight
from shared_computation.probes import kernel


def fetch(part):
    url, fd, start, end, size = part
    for attempt in range(6):
        try:
            with urlopen(
                Request(url, headers={"Range": f"bytes={start}-{end}"}), timeout=90
            ) as response:
                if (
                    response.headers.get("Content-Range")
                    != f"bytes {start}-{end}/{size}"
                ):
                    raise ValueError("Unexpected checkpoint range")
                while start <= end:
                    data = response.read(min(4 * 1024**2, end + 1 - start))
                    if not data or os.pwrite(fd, data, start) != len(data):
                        raise OSError("Short transfer")
                    start += len(data)
            return
        except OSError:
            if attempt == 5:
                raise
            time.sleep(2**attempt)


@contextmanager
def snapshot(meta, local=False):
    # A private, temporary RAM snapshot leaves the shared staging slot untouched.
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        parts = []
        for name, entry in meta["files"].items():
            if name.endswith(".safetensors"):
                fd = os.memfd_create(name)
                stack.callback(os.close, fd)
                path = Path(f"/proc/self/fd/{fd}")
                if local:
                    with (stage_grid.DEST / name).open("rb") as source:
                        while chunk := source.read(8 * 1024**2):
                            if os.write(fd, chunk) != len(chunk):
                                raise OSError("Short RAM snapshot")
                    (root / name).symlink_to(path)
                    continue
                size = entry["size"]
                url = f"{download_nemo.HUB}/{apertus.REPO}/resolve/{meta['revision']}/{name}"
                block = 128 * 1024**2
                for pos in range(0, size, block):
                    parts.append((url, fd, pos, min(pos + block, size) - 1, size))
            else:
                path = apertus.DEST / name
            (root / name).symlink_to(path)
        with ThreadPoolExecutor(8) as pool:
            for i, _ in enumerate(pool.map(fetch, parts), 1):
                if i % 24 == 0:
                    print(meta["branch"], i, len(parts))
        for name, entry in meta["files"].items():
            download_nemo.verify(root / name, entry)
        yield root


def readout(net, tok, rows, out):
    states = []

    def record(module, args, output):
        states.append(output[:, -1].detach().cpu().double().numpy())

    with ExitStack() as stack:
        stack.callback(net.model.layers[15].register_forward_hook(record).remove)
        for i in range(0, len(rows), 32):
            net(**model.inputs(rows[i : i + 32], tok, net.device), logits_to_keep=1)
    train = np.array([i for i, r in enumerate(rows) if r["split"] == "fit"])
    assert len(train) == 192 and all(rows[i]["language"] == "en" for i in train)
    gram = kernel(np.concatenate(states), train)
    labels = ["visible", "physical", "observer"]
    y = np.array([[r[k] for k in labels] for r in rows], dtype=int)
    reg = KernelRidge(kernel="precomputed", alpha=0.1).fit(
        gram[train], np.eye(2)[y[train]].reshape(len(train), -1)
    )
    pred = reg.predict(gram).reshape(len(y), 3, 2).argmax(-1)
    cache.save(
        out / "readout.json",
        [
            {
                "render_id": r["render_id"],
                "gold": y[i].tolist(),
                "pred": pred[i].tolist(),
                "labels": labels,
            }
            for i, r in enumerate(rows)
            if r["split"] == "dev"
        ],
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("age", choices=stage_grid.REVISIONS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=30)
    parser.add_argument("--local", action="store_true")
    parser.add_argument(
        "--after",
        type=Path,
        help="Wait for a previous job status file before touching the GPU",
    )
    args = parser.parse_args()
    tok = apertus.tokenizer()
    stories, questions = proposal.prepare(tok)
    hashes = {"stories": digest(stories), "questions": digest(questions)}
    for anchor in ("early", "apertus"):
        prior = json.loads(Path(f"runs/proposal-{anchor}/manifest.json").read_text())
        assert all(prior[k] == v for k, v in hashes.items())
    meta = (
        stage_grid.verify_snapshot(args.age)
        if args.local
        else stage_grid._metadata(args.age)
    )
    manifest = dict(
        **hashes,
        checkpoint=args.age,
        seed=args.seed,
        revision=meta["revision"],
        model=apertus.REPO,
        backend="sdpa",
        dtype="bf16",
        source={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), Path(proposal.__file__), Path(model.__file__))
        },
    )
    check_run(args.out, manifest, args.resume)
    cache.save(args.out / "snapshot.json", meta)
    print("Matched endpoints", hashes)
    with ExitStack() as stack:
        root = stack.enter_context(snapshot(meta, args.local))
        print("Verified", args.age)
        while args.after and not args.after.is_file():
            time.sleep(4)
        while torch.cuda.mem_get_info()[0] < 41 * 1024**3:
            time.sleep(12)
        if not (args.out / "environment.json").exists():
            preflight(args.out)
        net = (
            AutoModelForCausalLM.from_pretrained(
                root,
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
        behavior = proposal.run(net, tok, questions, args.out, False, False)
        print(behavior)
        readout(net, tok, stories, args.out)
        cache.save(
            args.out / "status.json",
            {
                "manifest": digest(manifest),
                "behavior": behavior,
                "passed": behavior["screens"]["en-explicit"],
                "reason": "Original English explicit behavior point screen",
                "paths": ["answers", "behavior.csv", "readout.json"],
                "stories": len(stories),
            },
        )


if __name__ == "__main__":
    main()
