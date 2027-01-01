"""Estimate scalar strengths only from archived qualification inputs."""

import argparse
import json
from pathlib import Path

import french_binding as runner
import qwen_holdout as base
import torch
import yaml

from shared_computation import holdout, model
from shared_computation.cache import save
from shared_computation.cli import check_run, digest, preflight
from shared_computation.score import score
from shared_computation.selective import QUERIES, Assay
from shared_computation.translated_binding import panel

ARMS = ("en", "zh", "uniform", "directional")


def gains(projections):
    receiver = projections["recipient-zh"][:48]

    def lengths(lang):
        donors = projections["donor-" + lang][:48].flip(1)
        return (donors - receiver).norm(dim=-1).mean(0)

    ratio = lengths("en") / lengths("zh")
    if ratio.shape != (2,) or not torch.isfinite(ratio).all() or ratio.min() <= 0:
        raise ValueError("Invalid gains")
    return ratio


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    worlds, links, _ = panel("zh")
    selected = worlds[:96]
    records = (
        selected,
        {w["world_id"]: links[w["world_id"]] for w in selected},
        [
            holdout.render(w, "zh", q, v)
            for w in selected
            for v in (False, True)
            for q in QUERIES
        ],
    )
    path = runner.PARENT / "zh-axes.pt"
    previous = Path("runs/binding-zh-jan01-v1")
    original = json.loads((previous / "manifest.json").read_text())
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    if runner.sha(path) != original["axes"] or cfg != original["config"]:
        raise ValueError("Parent changed")
    axes = torch.load(path, map_location="cuda", weights_only=True)
    ratio = gains(axes["projected"])
    manifest = {
        "axes": runner.sha(path),
        "target": "zh",
        "arms": list(ARMS),
        "parent": runner.sha(previous / "manifest.json"),
        "config": cfg,
        "inputs": digest(records),
        "code": runner.sha(Path(__file__)),
        "gains": ratio.tolist(),
    }
    out = args.out
    check_run(out, manifest, False)
    preflight(out)
    tok = model.tokenizer(cfg)
    tok.chat_template = base.MONOLINGUAL_CHAT
    net = model.load(cfg)
    task = Assay(net, tok, records, "zh", QUERIES)
    base.verify_sites(task, tok, "zh")
    for r in records[2]:
        base.verify_chat(tok, r)
    save(out / "panel.json", records)
    save(out / "clean.json", base.clean(task))
    chart = base.chart(axes["lines"], "zh")
    print(manifest["gains"], flush=True)
    for arm in ARMS:
        results = []
        for start in range(0, len(task.keys), 32):
            keys = task.keys[start : start + 32]
            pairs = [(w, v) for w, v, _ in keys[::4]]
            dx = runner.edit(
                task, axes, pairs, "en" if arm == "en" else "zh", 93 + start, "zh"
            )[0]
            if arm == "uniform":
                dx = dx * ratio[0]
            elif arm == "directional":
                dx = dx * ratio[[int(v) for _, v in pairs]][:, None, None]
            values = base.coordinates(dx, chart).tolist()
            batch = [task.data[k] for k in keys]
            preds = score(batch, task.forward(keys, dx.repeat_interleave(4, dim=0)))
            for j, (r, pred) in enumerate(zip(batch, preds, strict=True)):
                results.append(
                    {
                        **pred,
                        "shift": values[j // 4],
                        "render_id": r["render_id"],
                        "prompt_checksum": r["prompt_checksum"],
                    }
                )
        save(out / (arm + ".json"), results)
        print(arm, len(results), flush=True)
    save(
        out / "status.json",
        {
            "complete": True,
            "manifest": digest(manifest),
            "hashes": {a: runner.sha(out / (a + ".json")) for a in ("clean", *ARMS)},
        },
    )


if __name__ == "__main__":
    main()
