"""Access with two witnesses, both polarities and identical words within each pair."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM

from experiments import (
    apertus,
    proposal,
    proposal_exchange,
    proposal_probes,
    stage_early,
)
from shared_computation import cache, model
from shared_computation.cli import check_run, digest, preflight
from shared_computation.score import score


def render(story, last):
    lang = story["language"]
    a = proposal.NAMES[lang].split()[story["agents"][1 - story["mover"]]]
    b = (
        ("小雪" if story["split"] == "fit" else "小安")
        if lang == "zh"
        else ("Nora" if story["split"] == "fit" else "Sara")
    )
    end = {"en": " this move.", "fr": " ce déplacement.", "zh": "这次移动。"}[lang]
    gap = "" if lang == "zh" else " "

    def sentence(name, v):
        return name + gap + proposal.CUES[lang][0][int(v)] + end

    original = sentence(a, story["visible"])
    if not story["text"].endswith(original):
        raise ValueError("Unexpected final sentence")
    tail = gap.join(
        sentence(a if v == story["visible"] else b, v) for v in [not last, last]
    )
    return {
        **story,
        "text": story["text"][: -len(original)] + tail,
        "render_id": story["render_id"] + f"-last{int(last)}",
        "last": last,
    }


def rows_for_test():
    for s in proposal.episodes():
        if s["template"] != "explicit":
            continue
        for last in [False, True]:
            r = render(s, last)
            q = next(proposal.prompts([dict(r, split="dev")]))
            assert q["query"] == "observer" and q["template"] == "explicit"
            yield {**q, "split": s["split"], "story": r["text"]}


def measure(net, tok, rows):
    saved = []
    output_rows = []
    for i in range(0, len(rows), 32):
        batch = rows[i : i + 32]
        prefix = tok([r["story"] for r in batch], add_special_tokens=True).input_ids
        pos = []
        for r, p in zip(batch, prefix, strict=True):
            if r["ids"][: len(p)] != p:
                raise ValueError("Unstable story boundary")
            pos.append(len(p) - 1 - len(r["ids"]))

        def hook(module, args, output, pos=pos):
            h = output[0] if isinstance(output, tuple) else output
            saved.append(
                torch.stack([h[list(range(len(pos))), pos], h[:, -1]], dim=1)
                .float()
                .cpu()
            )

        with net.model.layers[proposal_exchange.BLOCK].register_forward_hook(hook):
            logits = net(
                **model.inputs(batch, tok, net.device), logits_to_keep=1
            ).logits[:, -1]
        output_rows.extend(score(batch, logits))
    return torch.cat(saved), pd.DataFrame(
        [
            {
                **s,
                **{
                    k: r[k]
                    for k in (
                        "world_id",
                        "render_id",
                        "visible",
                        "last",
                        "split",
                        "language",
                        "observer",
                        "story",
                        "text",
                        "gold",
                    )
                },
            }
            for r, s in zip(rows, output_rows, strict=True)
        ]
    )


def classify(train_x, train_y, dev_x):
    w = proposal_exchange.axis(train_x, train_y)
    return ((dev_x - train_x.mean(0)) @ w > 0).numpy()


def analyze(folder, x, table):
    original, features, layers = proposal_probes.load(folder)
    proposal_probes.validate(original)
    fit = original.split.eq("fit").to_numpy()
    source = features[fit, layers.index(proposal_exchange.BLOCK)].float()
    y = torch.tensor(original.visible.to_numpy()[fit])
    train = table.split.eq("fit").to_numpy()
    dev = table[~train].copy()
    dev["frozen"] = classify(source, y, x[~train, 0]) == dev.visible
    for pos, name in enumerate(["story", "query"]):
        for label in ["visible", "observer"]:
            y = torch.tensor(table[label].to_numpy()[train])
            dev[f"{name}_{label}"] = (
                classify(x[train, pos], y, x[~train, pos]) == dev[label]
            )
    flags = [
        "frozen",
        "story_visible",
        "query_visible",
        "story_observer",
        "query_observer",
        "correct",
    ]
    result = []
    for lang, g in dev.groupby("language"):
        for key in flags:
            paired = g.groupby(["world_id", "last"])[key].all()
            result.append(
                {
                    "language": lang,
                    "metric": key,
                    "correct": int(g[key].sum()),
                    "n": len(g),
                    "both": int(paired.sum()),
                    "pairs": len(paired),
                    "both_orders": int(paired.groupby(level=0).all().sum()),
                }
            )
    return dev, pd.DataFrame(result)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", choices=["early", "apertus"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    group = stage_early if args.checkpoint == "early" else apertus
    folder = Path("runs") / f"proposal-{args.checkpoint}"
    group.verify_snapshot()
    tok = group.tokenizer()
    rows = list(rows_for_test())
    proposal.encode(tok, rows)
    parent = json.loads((folder / "manifest.json").read_text())
    if (
        parent["revision"] != group.REV
        or digest(parent)
        != json.loads((folder / "status.json").read_text())["manifest"]
    ):
        raise ValueError("Incompatible source")
    manifest = {
        "parent": parent,
        "rows": digest(rows),
        "source": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), Path(proposal_exchange.__file__))
        },
    }
    check_run(args.out, manifest, False)
    preflight(args.out)
    net = (
        AutoModelForCausalLM.from_pretrained(
            group.DEST,
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="sdpa",
        )
        .eval()
        .requires_grad_(False)
    )
    x, table = measure(net, tok, rows)
    cache.atomic(args.out / "states.pt", x)
    dev, results = analyze(folder, x, table)
    dev.to_parquet(args.out / "predictions.parquet", index=False)
    cache.atomic(args.out / "scores.csv", results.to_csv(index=False))
    cache.save(args.out / "status.json", {"manifest": digest(manifest), "passed": None})
    print(results)


if __name__ == "__main__":
    main()
