"""CPU-only NLLB research back-translation of blinded review sentences."""

import argparse
import csv
import hashlib
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path
from urllib.request import Request, urlopen

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from experiments import download_nemo as files

REPO = "facebook/nllb-200-distilled-600M"
REV = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
TAGS = {"sw": "swh_Latn", "ha": "hau_Latn", "yo": "yor_Latn"}
MODEL = "pytorch_model.bin"
AUX = [
    "config.json",
    "generation_config.json",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
]


def sentences():
    for lang in TAGS:
        inputs = [
            Path("reports/review") / f"{lang}.csv",
            Path("reports/evidence/dec31/language") / f"{lang}-supplement.csv",
        ]
        for path in inputs:
            with path.open() as f:
                for r in csv.DictReader(f):
                    text = r["story_and_question"]
                    if hashlib.sha256(text.encode()).hexdigest()[:12] != r["id"]:
                        raise ValueError("Invalid id")
                    rule, story, question, _options, *extra = text.splitlines()
                    for kind, line in [
                        ("rule", rule),
                        ("story", story),
                        ("question", question),
                        *(("reminder", x) for x in extra),
                    ]:
                        parts = line.split(". ")
                        for i, part in enumerate(parts):
                            yield {
                                "lang": lang,
                                "id": r["id"],
                                "kind": kind,
                                "sentence": i,
                                "text": part + ("." if i < len(parts) - 1 else ""),
                            }


def load(root, fd, out):
    with urlopen(
        f"{files.HUB}/api/models/{REPO}/revision/{REV}?blobs=true", timeout=60
    ) as f:
        meta = json.load(f)
    if (
        meta["sha"] != REV
        or meta["cardData"]["license"] != "cc-by-nc-4.0"
        or meta["gated"]
    ):
        raise ValueError("Unexpected terms")
    entries = {
        x["rfilename"]: x for x in meta["siblings"] if x["rfilename"] in [MODEL, *AUX]
    }
    (out / "model.json").write_text(
        json.dumps(
            {
                "repo": REPO,
                "revision": REV,
                "license": meta["cardData"]["license"],
                "files": entries,
            },
            indent=2,
        )
    )
    for name in AUX:
        with urlopen(f"{files.HUB}/{REPO}/resolve/{REV}/{name}", timeout=60) as f:
            (root / name).write_bytes(f.read())
        files.verify(root / name, entries[name])
    # RAM-backed temporary weights avoid competing with the pretraining slot on disk.
    size = entries[MODEL]["size"]

    def fetch(start):
        end = min(start + 128 * 1024**2, size) - 1
        for i in range(4):
            try:
                request = Request(
                    f"{files.HUB}/{REPO}/resolve/{REV}/{MODEL}",
                    headers={"Range": f"bytes={start}-{end}"},
                )
                with urlopen(request, timeout=90) as r:
                    if r.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise ValueError("Incomplete checkpoint")
                    pos = start
                    while pos <= end:
                        data = r.read(min(4 * 1024**2, end + 1 - pos))
                        if not data or os.pwrite(fd, data, pos) != len(data):
                            raise OSError("Short write")
                        pos += len(data)
                return
            except OSError:
                if i == 3:
                    raise

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, range(0, size, 128 * 1024**2)))
    (root / MODEL).symlink_to(f"/proc/self/fd/{fd}")
    files.verify(root / MODEL, entries[MODEL])
    print("verified", flush=True)
    return AutoModelForSeq2SeqLM.from_pretrained(
        root, local_files_only=True, trust_remote_code=False, weights_only=True
    ).eval()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    rows = list(sentences())
    out.mkdir(exist_ok=False, parents=True)
    result = []
    with (
        tempfile.TemporaryDirectory() as work,
        os.fdopen(os.memfd_create("nllb-600m"), "w+b") as f,
    ):
        root = Path(work)
        net = load(root, f.fileno(), out)
        for lang, tag in TAGS.items():
            tok = AutoTokenizer.from_pretrained(
                root, src_lang=tag, local_files_only=True
            )
            eng = tok.convert_tokens_to_ids("eng_Latn")
            if tok.unk_token_id in (eng, tok.convert_tokens_to_ids(tag)):
                raise ValueError("Missing language")
            inputs = sorted(
                {r["text"] for r in rows if r["lang"] == lang},
                key=lambda x: (len(x), x),
            )
            print(lang, len(inputs), flush=True)
            for batch in batched(inputs, 8):
                tokens = tok(list(batch), return_tensors="pt", padding=True)
                if (
                    tokens.input_ids.shape[1] > 512
                    or not (tokens.input_ids == tok.convert_tokens_to_ids(tag))
                    .any(1)
                    .all()
                ):
                    raise ValueError("Bad language or length")
                pred = net.generate(
                    **tokens,
                    forced_bos_token_id=eng,
                    num_beams=1,
                    do_sample=False,
                    max_new_tokens=90,
                )
                translations = tok.batch_decode(pred, skip_special_tokens=True)
                for text, english in zip(batch, translations, strict=True):
                    links = [r for r in rows if r["lang"] == lang and r["text"] == text]
                    result.append(
                        {
                            "language": lang,
                            "kind": links[0]["kind"],
                            "original": text,
                            "back_translation": english,
                            "ids": " ".join(r["id"] for r in links),
                        }
                    )
            with (out / "translations.csv").open("w") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(result[0]))
                writer.writeheader()
                writer.writerows(result)
    (out / "status.json").write_text(
        json.dumps(
            {
                "complete": True,
                "prompts": len({r["id"] for r in rows}),
                "distinct": len(result),
                "speaker_approved": False,
            }
        )
    )


if __name__ == "__main__":
    main()
