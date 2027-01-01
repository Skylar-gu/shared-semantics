"""Fit a non-observation polarity contrast, remove it from the Qwen seeing edit."""

import argparse
import hashlib
import json
import time
from itertools import batched
from pathlib import Path

import numpy as np
import torch
import yaml

from experiments import preference_edit as pe
from shared_computation import cache, model, negation
from shared_computation.cli import check_run, digest, preflight
from shared_computation.selective import LAYER, QUERIES

PARENT = Path("runs/preference-edit-v2")
# English inflected form and stem, French third person singular, Mandarin verb.
GROUPS = [
    (
        (" this package.\n", " ce colis.\n", "这个包裹。\n"),
        """
opens open ouvre 打开
seals seal scelle 封好
sends send envoie 寄出
receives receive reçoit 收到
weighs weigh pèse 称
delivers deliver livre 递送
labels label étiquette 标记
returns return renvoie 退回""",
    ),
    (
        (" this shirt.\n", " cette chemise.\n", "这件衬衫。\n"),
        """
wears wear porte 穿
irons iron repasse 熨
folds fold plie 折叠
sews sew coud 缝制
mends mend répare 缝补
washes wash lave 洗
dries dry sèche 晾干
buttons button boutonne 扣好""",
    ),
    (
        (" this apple.\n", " cette pomme.\n", "这个苹果。\n"),
        """
peels peel épluche 削
eats eat mange 吃
bites bite croque 咬
cuts cut coupe 切
picks pick cueille 采摘
buys buy achète 购买
grates grate râpe 擦碎
throws throw lance 扔""",
    ),
    (
        (" this pie.\n", " cette tarte.\n", "这块蛋糕。\n"),
        """
bakes bake cuit 烘烤
decorates decorate décore 装饰
serves serve sert 端上
orders order commande 订购
shares share partage 分享
tastes taste goûte 品尝
finishes finish termine 吃完
sells sell vend 卖""",
    ),
]
LANGS = ("en", "fr", "zh")


def forms(lang):
    for group, (tails, verbs) in enumerate(GROUPS):
        for line in verbs.strip().splitlines():
            pos, stem, fr, zh = line.split()
            neg = ("n’" if fr[0] in "aeioué" else "ne ") + fr + " pas"
            neg, pos = {
                "en": ("does not " + stem, pos),
                "fr": (neg, fr),
                "zh": ("没有" + zh, zh + "了"),
            }[lang]
            yield group, neg, pos, tails[LANGS.index(lang)]


def prepare(tok):
    prior = json.loads((PARENT / "manifest.json").read_text())
    assert digest(prior) == json.loads((PARENT / "status.json").read_text())["manifest"]
    fits, dev, sites = pe.prepare(tok)
    assert digest(fits) == prior["fit"] and digest(dev) == prior["dev"]
    selected = np.random.default_rng(30).choice(64, 8, replace=False)
    train = {}
    for l in LANGS:
        dev[l] = [r for r in dev[l] if r["query"] in QUERIES]
        rows = []
        for j, (group, neg, pos, tail) in enumerate(forms(l)):
            suffix = tok.encode(tail, add_special_tokens=False)
            assert len(suffix) == len(sites[l]) - 1, (l, tail, suffix)
            for i in selected:
                original = fits[l]["seeing"][2 * i]
                text = original["text"]
                start = original["spans"]["visibility"][0]
                prefix = "<|im_start|>user\n" + text[:start]
                for v, word in enumerate((neg, pos)):
                    phrase = prefix + word + tail
                    ids = tok.encode(phrase, add_special_tokens=False)
                    assert (
                        ids[-len(suffix) :] == suffix
                        and tok.decode(ids[: -len(suffix)]) == prefix + word
                    ), (word, tail, tok.decode(ids[: -len(suffix)]))
                    k = len(ids) - len(sites[l])
                    rows.append(
                        {
                            "world": original["world_id"],
                            "verb": j,
                            "group": group,
                            "positive": bool(v),
                            "word": word,
                            "text": phrase,
                            "ids": ids,
                            "positions": {s: k + n for n, s in enumerate(sites[l])},
                        }
                    )
        assert (
            len(rows) == 512
            and len({r["word"] for r in rows}) == 64
            and len(dev[l]) == 448
        )
        train[l] = rows
    return train, dev, sites


def source_vectors(lang):
    features = torch.load(
        PARENT / f"{lang}-fit.pt", weights_only=True, map_location="cpu"
    )
    old = torch.load(
        PARENT / f"{lang}-vectors.pt", weights_only=True, map_location="cpu"
    )
    for k, data in features.items():
        torch.testing.assert_close(
            old[k], (data[1::2].float() - data[::2].float()).mean(0), rtol=0, atol=0
        )
    return old["seeing"], old["preference"]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    tok = model.tokenizer(cfg)
    train, dev, sites = prepare(tok)
    vectors = {l: source_vectors(l) for l in LANGS}
    files = [
        Path(__file__),
        Path(pe.__file__),
        Path(negation.__file__),
        PARENT / "manifest.json",
        *[PARENT / f"{l}-fit.pt" for l in LANGS],
    ]
    manifest = {
        "scripts_and_inputs": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files
        },
        "config": cfg,
        "model": model.source(cfg),
        "train": digest(train),
        "dev": digest(dev),
        "layer": LAYER,
        "seed": 30,
        "sites": sites,
        "batch": 32,
    }
    print("Validated", digest(manifest), flush=True)
    if args.validate:
        return
    out = args.out
    check_run(out, manifest, args.resume)
    assert not (out / "status.json").exists()
    if not (out / "environment.json").exists():
        preflight(out)
    cache.save(out / "panels.json", {"train": train, "dev": dev})
    started = time.monotonic()
    net = model.load(cfg)
    hooks = tuple(net.model.layers[LAYER]._forward_hooks)
    for l in LANGS:
        path = out / f"{l}-states.pt"
        if not path.exists():
            x = pe.capture(net, tok, train[l], sites[l], 32)
            cache.atomic(path, x.unflatten(0, (32, 8, 2)))
        states = torch.load(path, weights_only=True, map_location="cpu")
        edits = negation.shifts(*vectors[l], states.float().mean(1))
        path = out / f"{l}-vectors.pt"
        if path.exists():
            torch.testing.assert_close(
                edits,
                torch.load(path, map_location="cpu", weights_only=True),
                rtol=0,
                atol=0,
            )
        else:
            cache.atomic(path, edits)
        print(l, "fit done", round(time.monotonic() - started, 1), flush=True)
    total = 0
    for l in LANGS:
        edits = torch.load(
            out / f"{l}-vectors.pt", weights_only=True, map_location=net.device
        )
        for i, batch in enumerate(batched(dev[l], 32)):
            path = out / f"{l}-{i:02}.json"
            if not path.exists():
                cache.save(path, list(pe.trial(net, tok, batch, sites[l], edits)))
            data = json.loads(path.read_text())
            assert [(r["render_id"], r["arm"]) for r in data] == [
                (r["render_id"], arm) for arm in edits for r in batch
            ]
            total += len(data)
            if (i + 1) % 7 == 0:
                print(l, i + 1, "/14", round(time.monotonic() - started, 1), flush=True)
    assert tuple(net.model.layers[LAYER]._forward_hooks) == hooks
    cache.save(
        out / "status.json",
        {
            "complete": True,
            "manifest": digest(manifest),
            "rows": total,
            "seconds": time.monotonic() - started,
            "peak": torch.cuda.max_memory_reserved(),
        },
    )


if __name__ == "__main__":
    main()
