"""Verify the frozen AfriCOMET QE and AfroXLM-R tokenizer for a CPU-only audit."""

import json
import shutil
from pathlib import Path
from urllib.request import urlopen

from experiments import download_nemo as files

DEST = Path("/dev/shm/shared-semantics-africomet")
MODELS = {
    "masakhane/africomet-qe-stl": (
        "4744afa8079845e8479fa1ca2a230817b7e9bed2",
        "apache-2.0",
        ["checkpoints/model.ckpt", "hparams.yaml"],
    ),
    "Davlan/afro-xlmr-large": (
        "7036fa1ed38d3418a122d3c7e00d5c748ed29f08",
        "mit",
        [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "sentencepiece.bpe.model",
        ],
    ),
}


def stage():
    DEST.mkdir(mode=0o700, exist_ok=True)
    (DEST / "checkpoints").mkdir(exist_ok=True)
    records = {}
    for repo, (revision, license_id, names) in MODELS.items():
        with urlopen(
            f"{files.HUB}/api/models/{repo}/revision/{revision}?blobs=true", timeout=60
        ) as stream:
            meta = json.load(stream)
        if (
            meta["sha"] != revision
            or meta["cardData"]["license"] != license_id
            or meta["gated"]
        ):
            raise ValueError("Unexpected revision or terms")
        records[repo] = {
            "revision": revision,
            "license": license_id,
            "files": {
                f["rfilename"]: f for f in meta["siblings"] if f["rfilename"] in names
            },
        }
        if set(records[repo]["files"]) != set(names):
            raise ValueError("Missing files")
    reserve = 1536 * 1024**2
    remaining = sum(
        f["size"]
        for m in records.values()
        for k, f in m["files"].items()
        if not (DEST / k).exists() and not (DEST / (k + ".partial")).exists()
    )
    if shutil.disk_usage(DEST).free < remaining + reserve:
        raise RuntimeError("Insufficient shared memory")
    prior = files.RESERVE
    try:
        files.RESERVE = reserve
        for repo, meta in records.items():
            for f in meta["files"].values():
                files.download(f, repo, meta["revision"], DEST)
    finally:
        files.RESERVE = prior
    (DEST / "snapshot.json").write_text(json.dumps(records, sort_keys=True))


def verify():
    records = json.loads((DEST / "snapshot.json").read_text())
    for repo, (revision, license_id, names) in MODELS.items():
        m = records[repo]
        if (m["revision"], m["license"], set(m["files"])) != (
            revision,
            license_id,
            set(names),
        ):
            raise ValueError("Unpinned input")
        for name in names:
            files.verify(DEST / name, m["files"][name])
    return records


if __name__ == "__main__":
    stage()
    verify()
