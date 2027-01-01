"""Word and short-phrase controls at Qwen decoder output 20."""

import argparse
import hashlib
import json
from itertools import batched, combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from experiments.qwen_ablation import dev_rows
from shared_computation import cache, model
from shared_computation.cli import check_run, digest, preflight
from shared_computation.selective import LAYER

FOCAL = {
    "en": ["sees", "likes", "witnesses", "misses", "does not see", "does not like"],
    "fr": ["voit", "aime", "voit", "rate", "ne voit pas", "n’aime pas"],
    "zh": ["看到了", "喜欢", "目睹了", "错过了", "没有看到", "不喜欢"],
}
OTHER = {
    "en": "opens writes builds reads drinks runs carries paints hears buys plants folds draws pushes counts cleans sings closes washes cooks sells smiles sleeps dances",
    "fr": "ouvre écrit construit lit boit court porte peint entend achète plante plie dessine pousse compte nettoie chante ferme lave cuisine vend sourit dort danse",
    "zh": "打开 写 建造 阅读 喝 跑 搬 绘画 听见 买 种植 折叠 画 推 数 打扫 唱 关闭 洗 烹饪 卖 微笑 睡觉 跳舞",
}
MATCHES = np.random.default_rng(30).permutation(24).reshape(-1, 2) + 6


def panels(tok):
    dev = dev_rows()
    for lang, focal in FOCAL.items():
        words = focal + OTHER[lang].split()
        assert len(words) == 30 and len(set(words[6:])) == 24
        prefix = {"isolated": ""}
        for r in dev[lang]:
            if r["query"] == "observer" and r["visible"]:
                text = r["text"][: r["spans"]["visibility"][0]]
                prefix[r["world_id"]] = "<|im_start|>user\n" + text
        assert len(prefix) == 57
        data = []
        for world, pre in prefix.items():
            for i, word in enumerate(words):
                s = pre + word
                enc = tok(s, add_special_tokens=False, return_offsets_mapping=True)
                j = next(
                    j for j, (_, b) in enumerate(enc.offset_mapping) if b > len(pre)
                )
                ids = enc.input_ids
                assert tok.decode(ids[j:]).strip() == word
                data.append(
                    {
                        "world": world,
                        "index": i,
                        "word": word,
                        "ids": ids,
                        "n": len(ids) - j,
                    }
                )
        yield lang, data


def capture(net, tok, batch):
    records = []

    def hook(module, inputs, out):
        h = out[0] if isinstance(out, tuple) else out
        n = torch.tensor([r["n"] for r in batch], device=h.device)
        mask = torch.arange(h.shape[1], 0, -1, device=h.device)[None, :] <= n[:, None]
        x = h.float() * mask[:, :, None]
        records.append(
            torch.stack(
                [
                    x.sum(1) / n[:, None],
                    F.normalize(x, dim=-1).sum(1) / n[:, None],
                    x[:, -1],
                ],
                1,
            ).cpu()
        )

    handle = net.model.layers[LAYER].register_forward_hook(hook)
    try:
        net(**model.inputs(batch, tok, net.device), logits_to_keep=1)
    finally:
        handle.remove()
    (features,) = records
    return features


def compare(folder, out):
    manifest = json.loads((folder / "manifest.json").read_text())
    status = json.loads((folder / "status.json").read_text())
    assert digest(manifest) == status["manifest"] and status["n"] == 5130
    inputs = {l: json.loads((folder / f"{l}.json").read_text()) for l in FOCAL}
    assert digest(inputs) == manifest["inputs"]
    frame = []
    for lang in FOCAL:
        data = json.loads((folder / f"{lang}.json").read_text())
        x = (
            torch.load(folder / f"{lang}.pt", map_location="cpu", weights_only=True)
            .double()
            .unflatten(0, (57, 30))
        )
        assert torch.isfinite(x).all() and (x.norm(dim=-1) > 0).all()
        words = [r["word"] for r in data[:30]]
        for k, r in enumerate(data):
            assert r["index"] == k % 30 and r["word"] == words[k % 30]
        for group, z in (("isolated", x[:1]), ("story", x[1:])):

            def record(kind, label, a, b, lang=lang, group=group, z=z):
                cos = F.cosine_similarity(a, b, dim=-1)
                normed = F.cosine_similarity(
                    F.normalize(a, dim=-1), F.normalize(b, dim=-1), dim=-1
                )
                torch.testing.assert_close(cos, normed)
                vals = cos.mean(0).tolist()
                frame.append(
                    {
                        "language": lang,
                        "context": group,
                        "kind": kind,
                        "pair": label,
                        "n": len(z),
                        "cosine": vals[0],
                        "unit_endpoint": normed[:, 0].mean().item(),
                        "cos_mean_raw": F.cosine_similarity(
                            a[:, 0].mean(0), b[:, 0].mean(0), dim=0
                        ).item(),
                        "cos_mean_unit": F.cosine_similarity(
                            F.normalize(a[:, 0], dim=-1).mean(0),
                            F.normalize(b[:, 0], dim=-1).mean(0),
                            dim=0,
                        ).item(),
                        "unit_tokens": vals[1],
                        "last": vals[2],
                        "norm_a": a[:, 0].norm(dim=-1).mean().item(),
                        "norm_b": b[:, 0].norm(dim=-1).mean().item(),
                    }
                )

            pairs = list(combinations(range(4), 2))
            for kind, idx in [
                ("affirmative", pairs),
                ("negation", [(0, 4), (1, 5)]),
                ("negative_verbs", [(4, 5)]),
                ("random", MATCHES),
            ]:
                for i, j in idx:
                    if words[i] == words[j]:
                        continue
                    label = words[i] + " / " + words[j]
                    if any(
                        r["language"] == lang
                        and r["context"] == group
                        and r["pair"] in (label, words[j] + " / " + words[i])
                        for r in frame
                    ):
                        continue
                    record(kind, label, z[:, i], z[:, j])
            for kind, y in (("delta", z), ("unit_delta", F.normalize(z, dim=-1))):
                record(
                    kind,
                    "see contrast / like contrast",
                    y[:, 0] - y[:, 4],
                    y[:, 1] - y[:, 5],
                )
    df = pd.DataFrame(frame)
    out.mkdir(exist_ok=True, parents=True)
    df.to_csv(out / "words.csv", index=False)
    mean = df.groupby(["language", "context", "kind"]).agg(
        pairs=("n", "size"),
        contexts=("n", "first"),
        cosine=("cosine", "mean"),
        unit_endpoint=("unit_endpoint", "mean"),
        unit_tokens=("unit_tokens", "mean"),
        last=("last", "mean"),
        cos_mean_raw=("cos_mean_raw", "mean"),
        cos_mean_unit=("cos_mean_unit", "mean"),
        sd_pairs=("cosine", "std"),
    )
    mean.to_csv(out / "word-summary.csv")
    print(mean.round(3).to_string())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    if args.table:
        compare(args.out, args.table)
        return
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    tok = model.tokenizer(cfg)
    rows = dict(panels(tok))
    manifest = {
        "config": cfg,
        "source": model.source(cfg),
        "inputs": digest(rows),
        "layer": LAYER,
        "seed": 30,
        "random": MATCHES.tolist(),
        "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    print("Validated", digest(manifest), flush=True)
    if args.validate:
        return
    check_run(args.out, manifest, False)
    preflight(args.out)
    net = model.load(cfg)
    for lang, data in rows.items():
        cache.save(args.out / f"{lang}.json", data)
        parts = [capture(net, tok, b) for b in batched(data, 30)]
        cache.atomic(args.out / f"{lang}.pt", torch.cat(parts))
        print(lang, len(data), flush=True)
    cache.save(
        args.out / "status.json",
        {
            "complete": True,
            "manifest": digest(manifest),
            "n": sum(map(len, rows.values())),
        },
    )


if __name__ == "__main__":
    main()
