"""Stage only the final BLOOM 7B1 Transformers safetensors for local screening."""

import argparse
import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from urllib.request import urlopen

from experiments.download_nemo import HUB, RESERVE, download, verify

REPO = "bigscience/bloom-7b1"
REV = "6232703e399354503377bf59dfbb8397fd569e4a"
LICENSE = "bigscience-bloom-rail-1.0"
DEST = Path("/dev/shm/shared-semantics-bloom-7b1")
FILES = {
    "LICENSE",
    "config.json",
    "model.safetensors.index.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
}


def stage():
    with urlopen(f"{HUB}/api/models/{REPO}/revision/{REV}?blobs=true", timeout=30) as r:
        model = json.load(r)
    if (
        model["sha"],
        model["cardData"]["license"],
        model["gated"],
        model["config"]["model_type"],
    ) != (REV, LICENSE, False, "bloom"):
        raise ValueError("Unexpected revision, license, access or architecture")
    files = {f["rfilename"]: f for f in model["siblings"] if f["rfilename"] in FILES}
    if set(files) != FILES:
        raise ValueError("Unexpected Transformers file list")
    DEST.mkdir(mode=0o700, exist_ok=True)
    if (
        DEST.is_symlink()
        or DEST.stat().st_uid != os.getuid()
        or DEST.stat().st_mode & 0o077
    ):
        raise ValueError("Expected a private staging directory")
    needed = 0
    for name, file in files.items():
        path = DEST / name
        if not path.exists():
            temp = DEST / (name + ".partial")
            needed += file["size"] - (temp.stat().st_size if temp.exists() else 0)
    if shutil.disk_usage(DEST).free < RESERVE + needed + 256 * 1024**2:
        raise RuntimeError("Insufficient space for snapshot and reserve")
    fetch = partial(download, repo=REPO, revision=REV, dest=DEST)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, sorted(files.values(), key=lambda e: e["size"])))
    manifest = {"repo": REPO, "revision": REV, "license": LICENSE, "files": files}
    (DEST / "snapshot.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    )
    return manifest


def verify_snapshot():
    meta = json.loads((DEST / "snapshot.json").read_text())
    if (meta["repo"], meta["revision"], meta["license"], set(meta["files"])) != (
        REPO,
        REV,
        LICENSE,
        FILES,
    ):
        raise ValueError("Unexpected snapshot")
    for name, entry in meta["files"].items():
        verify(DEST / name, entry)
    return meta


def tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        DEST,
        local_files_only=True,
        use_fast=True,
        trust_remote_code=False,
        padding_side="left",
    )
    if not tok.is_fast or tok.pad_token_id != 3:
        raise ValueError("Unexpected tokenizer")
    return tok


def check_tokens(tok):
    pairs = [
        ("The key is in the", (" red", " white")),
        ("La clé est dans la boîte", (" rouge", " blanche")),
        ("钥匙在", ("红", "白")),
    ]
    table = {}
    for prefix, words in pairs:
        ids = tok(prefix).input_ids
        for word in words:
            full = tok(prefix + word).input_ids
            extra = full[len(ids) :]
            if full[: len(ids)] != ids or tok.decode(extra) != word:
                raise ValueError(f"Unstable boundary at {prefix!r} + {word!r}")
            table[word] = extra
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("stage", "verify", "tokens"))
    args = parser.parse_args()
    if args.action == "stage":
        stage()
    elif args.action == "verify":
        verify_snapshot()
    if args.action != "tokens":
        print(
            "Manifest SHA-256",
            hashlib.sha256((DEST / "snapshot.json").read_bytes()).hexdigest(),
        )
    print(json.dumps(check_tokens(tokenizer()), ensure_ascii=False))


if __name__ == "__main__":
    main()
