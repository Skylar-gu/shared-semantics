"""Verify the earliest published Apertus 8B pretraining branch against the 15T anchor."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from experiments import apertus
from experiments.download_nemo import HUB, verify
from experiments.download_nemo import stage as fetch

REPO = apertus.REPO
REV = "4d1413654b70c14a00c6c3179fc227b5d155ce9e"
BRANCH = "step50000-tokens210B"
DEST = Path("/dev/shm/shared-semantics-apertus-210b")


def compare_files(files):
    anchor = json.loads((apertus.DEST / "snapshot.json").read_text())
    if (anchor["repo"], anchor["revision"], set(files)) != (
        REPO,
        apertus.REV,
        apertus.FILES,
    ):
        raise ValueError("Expected the checked 15T reference and matching file list")
    for name, value in files.items():
        ref = anchor["files"][name]
        equal = value.get("lfs", {}).get("sha256", value["blobId"]) == ref.get(
            "lfs", {}
        ).get("sha256", ref["blobId"])
        if equal == name.endswith(".safetensors"):
            raise ValueError(
                f"Expected matching configuration, tokenizer and index, distinct shards: {name}"
            )


def stage():
    with urlopen(
        f"{HUB}/api/models/{REPO}/revision/{BRANCH}?blobs=true", timeout=30
    ) as f:
        meta = json.load(f)
    if meta["sha"] != REV or meta["gated"]:
        raise ValueError("Unexpected branch commit or access")
    compare_files(
        {e["rfilename"]: e for e in meta["siblings"] if e["rfilename"] in apertus.FILES}
    )
    fetch(REPO, REV, DEST, apertus.FILES, license_revision=apertus.CARD_REV)


def verify_snapshot():
    meta = json.loads((DEST / "snapshot.json").read_text())
    if (meta["repo"], meta["revision"], meta["license_revision"]) != (
        REPO,
        REV,
        apertus.CARD_REV,
    ):
        raise ValueError("Unexpected snapshot")
    compare_files(meta["files"])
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
    if not tok.is_fast or tok.bos_token_id != 1 or tok.pad_token_id != 3:
        raise ValueError("Unexpected tokenizer special tokens")
    tok.chat_template = apertus.BASE_TEMPLATE
    return tok


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("stage", "verify"))
    args = parser.parse_args()
    if args.action == "stage":
        stage()
    else:
        verify_snapshot()
    print(
        "Manifest SHA-256",
        hashlib.sha256((DEST / "snapshot.json").read_bytes()).hexdigest(),
    )
    print(apertus.validate(tokenizer()))
