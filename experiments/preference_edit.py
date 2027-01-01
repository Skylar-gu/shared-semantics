"""Does inserting a preference difference at the visibility clause change beliefs?"""

import argparse
import hashlib
import json
import time
from itertools import batched
from pathlib import Path

import torch
import yaml

from experiments import qwen_ablation as qa
from shared_computation import cache, model, preference, score
from shared_computation.cli import check_run, digest, preflight
from shared_computation.selective import LAYER

ARCHIVE = Path("runs/polarity-corrected-v2")
LINES = Path("runs/components/consensus.pt")
FIXED = Path("runs/common-donor/coordinates.pt")


def basis(lang):
    u = torch.load(LINES, weights_only=True, map_location="cpu").float()
    # Flatten the isometric four-position chart used in the original donor study.
    return qa.ab.lift(lang, torch.eye(4), u).flatten(1)


def prepare(tok):
    fits, dev, sites = qa.prepare(tok)
    for lang in fits:
        pref = []
        for r in fits[lang]:
            neg, pos, tail, _ = qa.PREF[lang]
            text = r["text"]
            a = r["spans"]["visibility"][0]
            end = r["spans"]["event_end"][1]
            word = pos if r["visible"] else neg
            clause = text[:a] + word + tail + text[end - 1]
            # The unchanged question follows every captured site.
            pref.append(
                {
                    "language": lang,
                    "query": "preference",
                    "world_id": r["world_id"],
                    "visible": r["visible"],
                    "codes": r["codes"],
                    "gold": r["gold"],
                    "render_id": r["render_id"] + "-pref",
                    "text": clause + "\n" + text[end:].lstrip(),
                    "spans": {
                        "visibility": [a, a + len(word)],
                        "event_end": [len(clause) - 1, len(clause)],
                    },
                }
            )
        if qa.encode(tok, pref) != sites[lang]:
            raise ValueError("Fit mismatch")
        if {r["world_id"] for r in pref} & {r["world_id"] for r in dev[lang]}:
            raise ValueError("Overlapping fit and evaluation")
        fits[lang] = {"seeing": fits[lang], "preference": pref}
    return fits, dev, sites


def capture(net, tok, rows, sites, size):
    values = []
    for batch in batched(rows, size):
        with cache.capture(net, batch, [LAYER], sites) as features:
            net(**model.inputs(batch, tok, net.device), logits_to_keep=1)
        values.append(features[0].cpu())
    return torch.cat(values)


def replay(net, tok, lang):
    rows = [
        r
        for p in sorted(ARCHIVE.glob(f"{lang}-*.json"))
        for r in json.loads(p.read_text())
    ]
    assert len(rows) == 784
    for batch in batched(rows, 128):
        expected = [r["positions"].copy() for r in batch]
        score.encode(batch, tok, 512)
        for p, r in zip(expected, batch, strict=True):
            assert all(p[k] == v for k, v in r["positions"].items())
            r["positions"] = p
    sites = [str(j) for j in range(5 if lang == "fr" else 4)]
    raw = capture(net, tok, rows, sites, 32)
    coords = raw.float().flatten(1) @ basis(lang).T
    err = (coords - torch.tensor([r["z"] for r in rows])).abs().max().item()
    print(lang, "replay max error", err, flush=True)
    # Report replay deviations independently from the new intervention.
    if not torch.isfinite(raw).all():
        raise ValueError("Invalid replay")
    return raw


def trial(net, tok, rows, sites, shifts):
    col = torch.tensor([model.positions(rows, s) for s in sites], device=net.device).T
    ix = torch.arange(len(rows), device=net.device)[:, None]
    signs = torch.tensor([-1 if r["visible"] else 1 for r in rows], device=net.device)[
        :, None, None
    ]
    clean = None
    for arm, vector in shifts.items():
        stats = []

        def hook(module, inputs, out, vector=vector, stats=stats, arm=arm):
            h = out[0] if isinstance(out, tuple) else out
            x = h[ix, col]
            delta = signs * vector
            y = (x.float() + delta).to(h.dtype)
            stats.append((x, (y.float() - x.float()).flatten(1).norm(dim=1)))
            if arm == "clean":
                return out
            edited = h.clone()
            edited[ix, col] = y
            return (edited, *out[1:]) if isinstance(out, tuple) else edited

        handle = net.model.layers[LAYER].register_forward_hook(hook)
        try:
            logits = net(
                **model.inputs(rows, tok, net.device), logits_to_keep=1
            ).logits[:, -1]
        finally:
            handle.remove()
        ((x, norm),) = stats
        if arm == "clean":
            clean = x
        if not torch.equal(x, clean) or not torch.isfinite(logits).all():
            raise ValueError("Changed baseline or invalid scores")
        for r, p, n in zip(rows, score.score(rows, logits), norm.tolist(), strict=True):
            yield dict(render_id=r["render_id"], arm=arm, norm=n, **p)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    tok = model.tokenizer(cfg)
    default = tok.chat_template
    fits, dev, sites = prepare(tok)
    for lang in fits:
        b = basis(lang)
        torch.testing.assert_close(b @ b.T, torch.eye(4))
    parent = json.loads((ARCHIVE / "status.json").read_text())
    assert (
        digest(json.loads((ARCHIVE / "manifest.json").read_text()))
        == parent["manifest"]
    )
    prior = json.loads(Path("runs/qwen-ablation-v1/manifest.json").read_text())
    assert prior["dev"] == digest(dev)
    manifest = {
        "fit": digest(fits),
        "dev": digest(dev),
        "language": list(dev),
        "layer": LAYER,
        "model": model.source(cfg),
        "config": cfg,
        "sites": sites,
        "seed": 30,
        "batch": 24,
        "replay": parent["manifest"],
        "files": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                Path(preference.__file__),
                Path(qa.__file__),
                LINES,
                FIXED,
            ]
        },
    }
    print("Validated", digest(manifest), flush=True)
    if args.validate:
        return
    out = args.out
    check_run(out, manifest, args.resume)
    assert not (out / "status.json").exists()
    if not (out / "environment.json").exists():
        preflight(out)
    cache.save(out / "panels.json", {"fits": fits, "dev": dev})
    start = time.monotonic()
    net = model.load(cfg)
    hooks = tuple(net.model.layers[LAYER]._forward_hooks)
    tok.chat_template = default
    for lang in fits:
        path = out / f"{lang}-replay.pt"
        if not path.exists():
            cache.atomic(path, replay(net, tok, lang))
    tok.chat_template = qa.CHAT
    for lang in fits:
        path = out / f"{lang}-fit.pt"
        if not path.exists():
            features = {
                k: capture(net, tok, rows, sites[lang], 24)
                for k, rows in fits[lang].items()
            }
            cache.atomic(path, features)
        features = torch.load(path, weights_only=True, map_location="cpu")
        a, p = [
            (features[k][1::2].float() - features[k][::2].float()).mean(0)
            for k in ("seeing", "preference")
        ]
        print(lang, preference.geometry(p, a), flush=True)
        vectors = preference.shifts(p, a, basis(lang))
        cache.atomic(out / f"{lang}-vectors.pt", vectors)
    total = 0
    for lang, rows in dev.items():
        vectors = torch.load(
            out / f"{lang}-vectors.pt", weights_only=True, map_location=net.device
        )
        for i, batch in enumerate(batched(rows, 24)):
            path = out / f"{lang}-{i:02}.json"
            if not path.exists():
                cache.save(path, list(trial(net, tok, batch, sites[lang], vectors)))
            data = json.loads(path.read_text())
            assert [(r["render_id"], r["arm"]) for r in data] == [
                (r["render_id"], arm) for arm in vectors for r in batch
            ]
            total += len(data)
            if i % 7 == 6:
                print(
                    lang, i + 1, "/28", round(time.monotonic() - start, 1), flush=True
                )
    assert hooks == tuple(net.model.layers[LAYER]._forward_hooks)
    cache.save(
        out / "status.json",
        {
            "complete": True,
            "manifest": digest(manifest),
            "rows": total,
            "elapsed": time.monotonic() - start,
            "peak": torch.cuda.max_memory_reserved(),
        },
    )


if __name__ == "__main__":
    main()
