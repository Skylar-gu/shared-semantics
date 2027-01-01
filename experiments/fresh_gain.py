"""Final development replication using only new Mandarin donors and recipients."""

import argparse
import json
from pathlib import Path

import french_binding as runner
import qwen_holdout as base
import torch
import yaml

from shared_computation import fresh_mandarin as study
from shared_computation import model
from shared_computation.cache import save
from shared_computation.cli import check_run, digest, preflight
from shared_computation.selective import QUERIES, Assay

ARMS = ("unit", "scaled", "same", "random", "reverse")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    tok = model.tokenizer(cfg)
    tok.chat_template = base.MONOLINGUAL_CHAT
    panels = study.panels()
    base.validate(tok, {(k, "zh"): p for k, p in panels.items()})
    prior = set()
    for path in [
        runner.PARENT / "recipient-zh-panel.json",
        runner.PARENT / "donor-zh-panel.json",
        Path("runs/binding-zh-jan01-v1/panel.json"),
    ]:
        prior.update(r["prompt_checksum"] for r in json.loads(path.read_text())[2])
    fresh = {r["prompt_checksum"] for p in panels.values() for r in p[2]}
    if len(fresh) != 960 or fresh & prior:
        raise ValueError("Prompt reuse")
    axes_path = runner.PARENT / "zh-axes.pt"
    previous = json.loads(Path("runs/mandarin-gain-jan01-v1/manifest.json").read_text())
    if (
        previous["gains"][0] != study.GAIN
        or previous["axes"] != runner.sha(axes_path)
        or previous["config"] != cfg
    ):
        raise ValueError("Changed gain or model")
    out = args.out
    manifest = {
        "gain": study.GAIN,
        "panels": digest(panels),
        "seed": 147,
        "axes": runner.sha(axes_path),
        "config": cfg,
        "arms": list(ARMS),
        "scripts": [
            runner.sha(Path(x)) for x in (__file__, study.__file__, base.__file__)
        ],
    }
    check_run(out, manifest, False)
    preflight(out)
    save(out / "panels.json", panels)
    net = model.load(cfg)
    axes = torch.load(axes_path, map_location=net.device, weights_only=True)
    target = Assay(net, tok, panels["recipient"], "zh", QUERIES)
    donor = Assay(net, tok, panels["donor"], "zh", ["observer"])
    chart = base.chart(axes["lines"], "zh")
    save(out / "clean.json", base.clean(target))
    save(out / "donor.json", base.clean(donor))
    save(
        out / "coordinates.json",
        {
            k: base.coordinates(base.raw(t), chart).tolist()
            for k, t in [("recipient", target), ("donor", donor)]
        },
    )
    for arm in ARMS:
        results = []
        for i in range(0, len(target.keys), 32):
            keys = target.keys[i : i + 32]
            batch = [target.data[k] for k in keys]
            pairs = [(w, v) for w, v, _ in keys[::4]]
            receiver = torch.stack([target.vectors[p] for p in pairs])
            sender = torch.stack(
                [
                    donor.vectors[target.matches[w], v if arm == "same" else not v]
                    for w, v in pairs
                ]
            )
            mode = "opposite" if arm in ("unit", "scaled") else arm
            dx = base.intervention(
                mode,
                receiver,
                base.coordinates(sender, chart),
                axes["lines"],
                "zh",
                None,
                147 + i,
            )
            if arm != "unit":
                dx = dx * study.GAIN
            norms = dx.norm(dim=(-2, -1)).tolist()
            shifts = base.coordinates(dx, chart).tolist()
            preds = base.score(
                batch, target.forward(keys, dx.repeat_interleave(4, dim=0))
            )
            for j, (r, pred) in enumerate(zip(batch, preds, strict=True)):
                results.append(
                    {
                        **pred,
                        "render_id": r["render_id"],
                        "shift": shifts[j // 4],
                        "norm": norms[j // 4],
                    }
                )
        save(out / (arm + ".json"), results)
        print(arm, len(results), flush=True)
    save(
        out / "status.json",
        {
            "complete": True,
            "manifest": digest(manifest),
            "hashes": {
                a: runner.sha(out / (a + ".json"))
                for a in ("coordinates", "clean", "donor", *ARMS)
            },
        },
    )


if __name__ == "__main__":
    main()
