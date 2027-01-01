"""Continue the saved Mandarin top token when it was an answer prefix."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd
import torch
import yaml

from shared_computation import cache, model
from shared_computation.cli import check_run, digest, preflight
from shared_computation.handoff_prompts import COLORS


def summarize(rows):
    for r in rows:
        result = re.search("[红蓝绿黄黑白]色", r["completion"])
        r["ok"] = bool(result and COLORS["zh"].index(result.group()[0]) == r["gold"])
        r["missing"] = not result
    table = pd.DataFrame(rows)
    assert len(table) == table.render_id.nunique() == 2304
    scores = []
    for (shots, repeat), g in table.groupby(["shots", "repeat"]):
        obs = g[g.role == "observer"]
        both = obs.groupby("world_id").ok.all()
        changed = obs.groupby("world_id").gold.nunique().eq(2)
        hand = obs.groupby("world_id").handoff.all()
        assert len(both) == 96 and changed.sum() == 85 and hand.sum() == 55
        scores.append(
            {
                "shots": shots,
                "repeat": repeat,
                "prefix": g.completion.str.startswith("回答").sum(),
                "missing": g.missing.sum(),
                "hand55": both[hand].sum(),
                "changed85": both[changed].sum(),
                "all96": both.sum(),
                "observer192": obs.ok.sum(),
                "physical192": g[g.role == "W"].ok.sum(),
            }
        )
    return pd.DataFrame(scores)


@torch.inference_mode()
def main(argv=None, net=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=30)
    a = parser.parse_args(argv)
    prior = Path("runs/handoff-icl-v1")
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    tok = model.tokenizer(cfg)
    rows = [
        r
        for p in sorted(prior.glob("batch*.json"))
        for r in json.loads(p.read_text())
        if r["lang"] == "zh"
    ]
    manifest = {
        "config": cfg,
        "seed": a.seed,
        "inputs": digest(rows),
        "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    check_run(a.out, manifest, a.resume)
    pending = []
    for r in rows:
        r["completion"] = tok.decode([r["top"]])
        if r["completion"] == "回答":
            pending.append(r)
        elif not re.fullmatch("[红蓝绿黄黑白]色", r["completion"]):
            raise ValueError(r["completion"])
    assert len(pending) == 1149
    if not (a.out / "environment.json").exists():
        preflight(a.out)
    if net is None:
        net = model.load(cfg)
    for i in range(0, len(pending), 16):
        batch = pending[i : i + 16]
        path = a.out / f"batch-{i:04d}.json"
        if not path.exists():
            chats = tok.apply_chat_template(
                [[{"role": "user", "content": r["text"]}] for r in batch],
                tokenize=False,
                add_generation_prompt=True,
            )
            data = tok(chats, add_special_tokens=False).input_ids
            assert all(len(x) == r["tokens"] for x, r in zip(data, batch, strict=True))
            inputs = tok.pad(
                {
                    "input_ids": [
                        x + [r["top"]] for x, r in zip(data, batch, strict=True)
                    ]
                },
                padding=True,
                return_tensors="pt",
            ).to(net.device)
            generated = net.generate(
                **inputs,
                max_new_tokens=5,
                do_sample=False,
                top_k=None,
                top_p=None,
                temperature=None,
            )
            decoded = tok.batch_decode(
                generated[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
            )
            cache.save(
                path,
                {r["render_id"]: text for r, text in zip(batch, decoded, strict=True)},
            )
        extra = json.loads(path.read_text())
        for r in batch:
            r["completion"] += extra[r["render_id"]]
    result = summarize(rows)
    result.to_csv(a.out / "summary.csv", index=False)
    cache.save(
        a.out / "responses.json",
        [{k: r[k] for k in ("render_id", "gold", "completion", "ok")} for r in rows],
    )
    cache.save(
        a.out / "status.json",
        {
            "manifest": digest(manifest),
            "n": len(rows),
            "continued": len(pending),
            "passed": None,
            "reason": "Post hoc Mandarin full colors",
            "path": "summary.csv",
            "allocated": torch.cuda.max_memory_allocated(),
            "reserved": torch.cuda.max_memory_reserved(),
        },
    )
    print(result)


if __name__ == "__main__":
    main()
