"""Frozen Qwen coordinates on lexical observation and unrelated negation."""

import argparse
import hashlib
from pathlib import Path

import torch
import yaml
from calibration import challenge
from common_donor import chart
from transport import coordinates

from shared_computation import cache, model
from shared_computation.cli import check_run, digest, preflight
from shared_computation.score import encode, score

WORDS = {
    "en": ("misses", "witnesses"),
    "fr": ("rate", "voit"),
    "zh": ("错过了", "目睹了"),
}
REVERSED = {"en": "does not miss", "fr": "ne rate pas", "zh": "没有错过"}
PREFERENCE = {
    "en": ("does not like", "likes", " this song."),
    "fr": ("n’aime pas", "aime", " cette chanson."),
    "zh": ("不喜欢", "喜欢", "这次音乐会。"),
}


def panel(version=2):
    for row in challenge(version=version)[2]:
        if row["query"] != "observer":
            continue
        lang = row["language"]
        text = row["text"]
        start = row["spans"]["observer"][0]
        a, b = row["spans"]["visibility"]
        end = row["spans"]["event_end"][1]
        subject = text[start:a]
        sep = "" if lang == "zh" else " "
        lexical = subject + WORDS[lang][row["visible"]] + text[b:end]
        for form in ("original", "lexical", "reversed", "before", "after"):
            for positive in [False, True] if form in ("before", "after") else [None]:
                clause = lexical
                if form == "original":
                    clause = text[start:end]
                if form == "reversed" and row["visible"]:
                    clause = subject + REVERSED[lang] + text[b:end]
                if positive is not None:
                    neg, pos, tail = PREFERENCE[lang]
                    other = subject + (pos if positive else neg) + tail
                    clause = sep.join(
                        [other, lexical] if form == "before" else [lexical, other]
                    )
                new = text[:start] + clause + text[end:]
                endpoint = start + len(clause)
                line = (
                    clause
                    if form in ("original", "lexical", "reversed")
                    else (lexical if form == "before" else other)
                )
                predicate_end = endpoint - (len(tail) if form == "after" else end - b)
                assert line.startswith(subject)
                yield {
                    "world_id": row["world_id"],
                    "render_id": f"{row['render_id']}-{form}-{positive}",
                    "language": lang,
                    "visible": row["visible"],
                    "form": form,
                    "positive": positive,
                    "gold": row["gold"],
                    "codes": row["codes"],
                    "text": new,
                    "spans": {
                        "predicate": [
                            endpoint - len(line) + len(subject),
                            predicate_end,
                        ],
                        "end": [endpoint - 1, endpoint],
                    },
                }


def prepare(tok, version=2):
    rows = list(panel(version))
    assert len({r["render_id"] for r in rows}) == len(rows) == 2352
    for i in range(0, len(rows), 128):
        encode(rows[i : i + 128], tok, 512)
    for r in rows:
        p = r["positions"]
        width = p["end"] - p["predicate"] + 1
        if width != (5 if r["language"] == "fr" else 4):
            raise ValueError((r["text"], width))
        for j in range(width):
            p[str(j)] = p["predicate"] + j
        r["pieces"] = [tok.decode([x]) for x in r["ids"][p["predicate"] : p["end"] + 1]]
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=30)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument(
        "--zh-out",
        type=Path,
        help="Reuse the loaded checkpoint for the Mandarin completion check",
    )
    parser.add_argument("--version", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    tok = model.tokenizer(cfg)
    rows = prepare(tok, args.version)
    basis = Path("runs/components/consensus.pt")
    saved = Path("runs/common-donor/coordinates.pt")
    lines = torch.load(basis, map_location="cpu", weights_only=True)
    ref = torch.load(saved, map_location="cpu", weights_only=True)
    fixed = ref["fixed"]
    print(len(rows), fixed, sorted({tuple(r["pieces"]) for r in rows}))
    if args.validate:
        return
    manifest = {
        "seed": args.seed,
        "palette_version": args.version,
        "config": cfg,
        "model": model.source(cfg),
        "inputs": digest(rows),
        "source": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                basis,
                saved,
                Path(__file__),
                Path("experiments/common_donor.py"),
                Path("experiments/transport.py"),
            )
        },
    }
    check_run(args.out, manifest, args.resume)
    if not (args.out / "environment.json").exists():
        preflight(args.out)
    net = model.load(cfg)
    for lang in WORDS:
        mapping = chart(lines, lang)
        data = [r for r in rows if r["language"] == lang]
        sites = list(map(str, range(len(mapping[0]))))
        result = []
        for i in range(0, len(data), 32):
            batch = data[i : i + 32]
            path = args.out / f"{lang}-{i:03}.json"
            if not path.exists():
                with cache.capture(net, batch, [20], sites) as features:
                    logits = net(
                        **model.inputs(batch, tok, net.device), logits_to_keep=1
                    ).logits[:, -1]
                z = coordinates(features[0].cpu(), mapping)
                saved_rows = []
                for r, s, x in zip(batch, score(batch, logits), z, strict=True):
                    record = {k: v for k, v in r.items() if k != "ids"}
                    saved_rows.append(
                        dict(
                            **record,
                            **s,
                            z=x.tolist(),
                            projection=float(x @ fixed / (fixed @ fixed)),
                        )
                    )
                cache.save(path, saved_rows)
            import json

            result.extend(json.loads(path.read_text()))
        base = {
            (r["world_id"], r["visible"]): r["z"]
            for r in result
            if r["form"] == "original"
        }
        actual = torch.tensor(
            [base[w, v] for w in ref["dev_ids"] for v in (False, True)]
        ).reshape(56, 2, 4)
        print(
            lang,
            "max archived coordinate deviation",
            float((actual - ref["dev"][lang]).abs().max()),
        )
    cache.save(
        args.out / "status.json",
        {
            "n": len(rows),
            "manifest": digest(manifest),
            "passed": None,
            "reason": "Descriptive fixed-axis polarity controls",
            "path": "??-*.json",
            "allocated": torch.cuda.max_memory_allocated(),
            "reserved": torch.cuda.max_memory_reserved(),
        },
    )

    if args.zh_out:
        from experiments.handoff_zh import main as complete_colors

        torch.cuda.empty_cache()
        complete_colors(
            ["--out", str(args.zh_out)] + (["--resume"] if args.resume else []), net=net
        )


if __name__ == "__main__":
    main()
