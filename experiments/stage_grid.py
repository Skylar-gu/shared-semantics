"""One private two-mount staging slot for pinned Apertus 8B checkpoints.

    uv run --frozen python -m experiments.stage_grid stage 4200
    uv run --frozen python -m experiments.stage_grid verify 4200
    uv run --frozen python -m experiments.stage_grid stage 10172 --replace 4200

Only replace a temporary checkpoint after all readers have exited. Replacement
requires an exact prior key and refuses to touch partial or unexpected files.
"""

import argparse
import fcntl
import json
import os
import shutil
import stat
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from experiments import apertus, download_nemo, stage_early

REPO = apertus.REPO
REVISIONS = {
    "1050": "1d56454399306e0b66c0fc160143f9ff053a22ad",
    "2100": "72ee5e3f7b4b387250925ef169a890176a5be642",
    "6014": "333b12b18238f2bae005234dd1dd160b1096c754",
    "8072": "d5dcc6787dd3fb1f14d7a8015366fa6f8666e926",
    "4200": "b93c948b773faee1b59ca0aeec7a61f6341d921e",
    "10172": "46dc315fec26d57cfb76fe14076dbfb99a111497",
    "11852": "19e6dfe8660c0aa1a5494e93b1cab48ec6a07c1a",
    "13952": "57c9d5a5314a5d8a32b64cc9deb84043784fd74e",
}
STEPS = {
    "1050": 250000,
    "2100": 500000,
    "6014": 1432000,
    "8072": 1800000,
    "4200": 1000000,
    "10172": 2050000,
    "11852": 2250000,
    "13952": 2500000,
}
DEST = Path("/dev/shm/shared-semantics-apertus-grid")
DISK = Path(__file__).resolve().parents[1] / "data/models/apertus-grid"
RECORD = Path(__file__).resolve().parents[1] / "results/checkpoint-grid"
SHARD = "model-00002-of-00004.safetensors"
GIB = 1024**3


def _metadata(key):
    branch = f"step{STEPS[key]}-tokens{key}B"
    with urlopen(
        f"{download_nemo.HUB}/api/models/{REPO}/revision/{branch}?blobs=true",
        timeout=60,
    ) as f:
        meta = json.load(f)
    if meta["sha"] != REVISIONS[key] or meta["gated"]:
        raise ValueError(f"Unexpected revision or access for {branch}")
    with urlopen(
        f"{download_nemo.HUB}/api/models/{REPO}/revision/{apertus.CARD_REV}", timeout=60
    ) as f:
        card = json.load(f)
    if card["sha"] != apertus.CARD_REV or card["cardData"]["license"] != "apache-2.0":
        raise ValueError("Unexpected card or license")
    files = {
        e["rfilename"]: e for e in meta["siblings"] if e["rfilename"] in apertus.FILES
    }
    stage_early.compare_files(files)
    return {
        "repo": REPO,
        "revision": meta["sha"],
        "branch": branch,
        "tokens_b": key,
        "license_revision": apertus.CARD_REV,
        "files": files,
    }


def _private(path):
    if (
        path.resolve() != path
        or not path.is_dir()
        or path.stat().st_uid != os.getuid()
        or path.stat().st_mode & 0o077
    ):
        raise ValueError(f"Expected a private, non-symlinked directory: {path}")


def _regular(path):
    info = path.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_nlink != 1
    ):
        raise ValueError(f"Unowned or linked file: {path}")


def _paths(root):
    return {SHARD} if root == DISK else apertus.FILES - {SHARD}


def _marker(meta):
    return "apertus-grid-v1\n" + meta["revision"] + "\n"


def _prepare(root, meta):
    if not root.exists():
        root.mkdir(parents=True, mode=0o700)
        (root / ".grid-owner").write_text(_marker(meta))
    _private(root)
    _regular(root / ".grid-owner")
    if (root / ".grid-owner").read_text() != _marker(meta):
        raise ValueError(
            "Occupied staging slot. Use --replace OLD_KEY after readers exit."
        )
    names = _paths(root)
    allowed = names | {f"{name}.partial" for name in names} | {".grid-owner"}
    if root == DEST:
        allowed |= {SHARD, "snapshot.json"}
    for path in root.iterdir():
        if path.name not in allowed:
            raise ValueError(f"Unexpected file: {path}")
        if path == DEST / SHARD:
            if not path.is_symlink() or path.readlink() != DISK / SHARD:
                raise ValueError("Incorrect disk shard link")
        else:
            _regular(path)
    if root == DISK:
        # XFS can speculatively reserve twice the file size. Drop only
        # unwritten extents beyond EOF when resuming an interrupted transfer.
        part = DISK / (SHARD + ".partial")
        if part.exists():
            with part.open("ab") as stream:
                stream.truncate(stream.tell())
    needed = 0
    for name in names:
        path = root / name
        partial = root / f"{name}.partial"
        if path.exists() and partial.exists():
            raise ValueError("Duplicate partial and complete files")
        existing = path if path.exists() else partial
        saved = existing.stat().st_size if existing.exists() else 0
        remaining = meta["files"][name]["size"] - saved
        if remaining < 0:
            raise ValueError("Partial file too large")
        needed += remaining
    reserve = 5 * GIB if root == DISK else GIB
    if shutil.disk_usage(root).free < needed + reserve + 256 * 1024**2:
        raise RuntimeError(f"Insufficient space on {root}")


def _fetch(task):
    # Each worker runs in its own process. Parent's reserve stays unchanged.
    root, entry, revision = task
    download_nemo.RESERVE = 5 * GIB if root == DISK else GIB
    download_nemo.download(entry, REPO, revision, root)


def _snapshot(key):
    for root in (DEST, DISK):
        _private(root)
    _regular(DEST / "snapshot.json")
    meta = json.loads((DEST / "snapshot.json").read_text())
    if (meta["repo"], meta["revision"], meta["license_revision"], meta["tokens_b"]) != (
        REPO,
        REVISIONS[key],
        apertus.CARD_REV,
        key,
    ):
        raise ValueError("Wrong checkpoint in slot")
    stage_early.compare_files(meta["files"])
    _regular(RECORD / f"{key}.json")
    if meta != json.loads((RECORD / f"{key}.json").read_text()):
        raise ValueError("Snapshot differs from archived metadata")
    for root in (DEST, DISK):
        _regular(root / ".grid-owner")
        if (root / ".grid-owner").read_text() != _marker(meta):
            raise ValueError("Invalid owner marker")
        expected = _paths(root) | {".grid-owner"}
        if root == DEST:
            expected |= {SHARD, "snapshot.json"}
        if {p.name for p in root.iterdir()} != expected:
            raise ValueError(f"Unexpected files in {root}")
        for name in _paths(root):
            _regular(root / name)
    if not (DEST / SHARD).is_symlink() or (DEST / SHARD).readlink() != DISK / SHARD:
        raise ValueError("Unexpected shard location")
    return meta


def verify_snapshot(key):
    meta = _snapshot(str(key))
    for name, entry in meta["files"].items():
        download_nemo.verify(DEST / name, entry)
    return meta


def _release(old):
    # A complete, independently rehashed previous slot is required for rotation.
    verify_snapshot(old)
    (DEST / SHARD).unlink()
    (DEST / "snapshot.json").unlink()
    for root in (DEST, DISK):
        for name in _paths(root):
            (root / name).unlink()
        (root / ".grid-owner").unlink()
        root.rmdir()


def stage(key, replace=None):
    key = str(key)
    if key not in REVISIONS:
        raise ValueError(key)
    RECORD.mkdir(mode=0o700, parents=True, exist_ok=True)
    _private(RECORD)
    with (RECORD / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meta = _metadata(key)
        archive = RECORD / f"{key}.json"
        if archive.exists():
            _regular(archive)
            if meta != json.loads(archive.read_text()):
                raise ValueError("Checkpoint metadata changed")
        else:
            archive.write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")
        if replace is not None:
            if str(replace) == key:
                raise ValueError("Cannot replace a checkpoint with itself")
            _release(str(replace))
        for root in (DEST, DISK):
            _prepare(root, meta)
        if not (DISK / SHARD).exists():
            # Keep-size allocation requires an existing, owned regular file.
            partial = DISK / (SHARD + ".partial")
            if not partial.exists():
                partial.touch(exist_ok=False)
            _regular(partial)
            # Reserve exactly the payload without advancing the resume offset.
            subprocess.run(
                [
                    "fallocate",
                    "--keep-size",
                    "--length",
                    str(meta["files"][SHARD]["size"]),
                    DISK / (SHARD + ".partial"),
                ],
                check=True,
            )
        tasks = [
            (DISK if name == SHARD else DEST, e, meta["revision"])
            for name, e in meta["files"].items()
        ]
        with ProcessPoolExecutor(max_workers=5) as pool:
            list(
                pool.map(
                    _fetch,
                    sorted(tasks, key=lambda task: task[1]["size"], reverse=True),
                )
            )
        if not (DEST / SHARD).is_symlink():
            (DEST / SHARD).symlink_to(DISK / SHARD)
        if not (DEST / "snapshot.json").exists():
            (DEST / "snapshot.json").write_text(archive.read_text())
        return _snapshot(key)


def tokenizer(key):
    from transformers import AutoTokenizer

    _snapshot(str(key))
    tok = AutoTokenizer.from_pretrained(
        DEST,
        local_files_only=True,
        use_fast=True,
        trust_remote_code=False,
        padding_side="left",
    )
    if not tok.is_fast or tok.bos_token_id != 1 or tok.pad_token_id != 3:
        raise ValueError("Unexpected tokenizer special tokens")
    tok.chat_template = apertus.BASE_TEMPLATE
    return tok


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("stage", "verify", "metadata"))
    parser.add_argument("key", choices=REVISIONS)
    parser.add_argument("--replace", choices=REVISIONS)
    args = parser.parse_args()
    if args.replace and args.action != "stage":
        parser.error("--replace is only accepted by stage")
    if args.action == "metadata":
        print(json.dumps(_metadata(args.key), sort_keys=True, indent=2))
    else:
        meta = (
            stage(args.key, args.replace)
            if args.action == "stage"
            else verify_snapshot(args.key)
        )
        print(meta["branch"], meta["revision"], DEST)
        print(apertus.validate(tokenizer(args.key)))
