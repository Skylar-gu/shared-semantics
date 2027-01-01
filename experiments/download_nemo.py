"""Fetch the pinned Transformers snapshot without downloading duplicate weights."""

import functools
import hashlib
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from pathlib import Path
from urllib.request import Request, urlopen

REPO = "mistralai/Mistral-Nemo-Instruct-2407"
REV = "04d8a90549d23fc6bd7f642064003592df51e9b3"
DEST = Path("data/models/nemo")
HUB = "https://huggingface.co"
RESERVE = 10 * 1024**3
FILES = {
    "README.md",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors.index.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    *(f"model-{i:05d}-of-00005.safetensors" for i in range(1, 6)),
}


def verify(path, entry):
    size = entry["size"]
    if path.stat().st_size != size:
        raise ValueError(f"Unexpected size of {path}")
    if "lfs" in entry:
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        expected = entry["lfs"]["sha256"]
    else:
        actual = hashlib.sha1(f"blob {size}\0".encode() + path.read_bytes()).hexdigest()
        expected = entry["blobId"]
    if actual != expected:
        raise ValueError(f"Digest mismatch for {path}")


def download(entry, repo, revision, dest):
    name, size = entry["rfilename"], entry["size"]
    path = dest / name
    if path.exists():
        verify(path, entry)
        print("Verified", name, flush=True)
        return
    temp = dest / (name + ".partial")
    offset = temp.stat().st_size if temp.exists() else 0
    failures = 0
    while offset < size:
        end = min(offset + 256 * 1024**2, size) - 1
        headers = (
            {"Range": f"bytes={offset}-{end}"} if size > 16 * 1024**2 or offset else {}
        )
        request = Request(f"{HUB}/{repo}/resolve/{revision}/{name}", headers=headers)
        try:
            with urlopen(request, timeout=90) as response, temp.open("ab") as output:
                if (
                    headers
                    and response.headers.get("Content-Range")
                    != f"bytes {offset}-{end}/{size}"
                ):
                    raise ValueError(f"Unexpected range response for {name}")
                while offset <= end:
                    data = response.read(min(4 * 1024**2, end + 1 - offset))
                    if not data:
                        raise IncompleteRead(data)
                    if shutil.disk_usage(dest).free < RESERVE + 128 * 1024**2:
                        raise RuntimeError("Insufficient free disk for a safe transfer")
                    output.write(data)
                    offset += len(data)
            failures = 0
            print(name, offset, "/", size, flush=True)
        except (OSError, IncompleteRead) as error:
            failures += 1
            if failures >= 5:
                raise RuntimeError(f"Download failed for {name} at {offset}") from None
            print(name, type(error).__name__, getattr(error, "code", ""), flush=True)
            time.sleep(2**failures)
    verify(temp, entry)
    temp.rename(path)
    print("Verified", name, flush=True)


def stage(repo, revision, dest, files, *, license_revision=None):
    with urlopen(
        f"{HUB}/api/models/{repo}/revision/{revision}?blobs=true", timeout=30
    ) as r:
        model = json.load(r)
    license_revision = license_revision or revision
    card = model
    if license_revision != revision:
        with urlopen(
            f"{HUB}/api/models/{repo}/revision/{license_revision}", timeout=30
        ) as r:
            card = json.load(r)
    if (
        model["sha"] != revision
        or card["sha"] != license_revision
        or card["cardData"]["license"] != "apache-2.0"
    ):
        raise ValueError("Unexpected revision or license")
    entries = {e["rfilename"]: e for e in model["siblings"] if e["rfilename"] in files}
    if set(entries) != files:
        raise ValueError("Missing Transformers files")
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (
        dest.is_symlink()
        or dest.stat().st_uid != os.getuid()
        or dest.stat().st_mode & 0o022
    ):
        raise ValueError(f"Expected a private staging directory: {dest}")
    # Drop any speculative allocation beyond EOF on restart. A partial
    # file's logical size is always the length of the saved prefix.
    for name in entries:
        partial = dest / (name + ".partial")
        if partial.exists():
            with partial.open("r+b") as output:
                output.truncate(partial.stat().st_size)
    needed = sum(
        e["size"]
        - max(
            (
                p.stat().st_size
                for p in (dest / f, dest / (f + ".partial"))
                if p.exists()
            ),
            default=0,
        )
        for f, e in entries.items()
    )
    if shutil.disk_usage(dest).free < RESERVE + needed + 256 * 1024**2:
        raise RuntimeError("Insufficient free disk")
    # Reserve exactly the bytes for each large shard before parallel writes.
    # Linux keep-size preserves the resume position even if interrupted.
    for name, entry in entries.items():
        if name.endswith(".safetensors") and not (dest / name).exists():
            (dest / (name + ".partial")).touch(exist_ok=True)
            subprocess.run(
                [
                    "fallocate",
                    "--keep-size",
                    "--length",
                    str(entry["size"]),
                    dest / (name + ".partial"),
                ],
                check=True,
            )
    partial_download = functools.partial(
        download, repo=repo, revision=revision, dest=dest
    )
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(
            pool.map(
                partial_download, sorted(entries.values(), key=lambda e: e["size"])
            )
        )
    (dest / "snapshot.json").write_text(
        json.dumps(
            {
                "repo": repo,
                "revision": revision,
                "files": entries,
                "license_revision": license_revision,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    stage(REPO, REV, DEST, FILES)
