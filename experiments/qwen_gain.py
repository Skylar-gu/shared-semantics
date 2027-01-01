"""Constrained Qwen gain search and projection onto directions from two other languages."""

from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from calibration import (
    evaluate,
    fingerprint,
    options,
    passes,
    replay_challenge,
    start,
    summarize,
)
from component_study import LANGS, decompose, load, norm, observer_frame
from transport import projection
from transport_report import read

from shared_computation import model
from shared_computation.cache import atomic, save
from shared_computation.clause import development_panel
from shared_computation.cli import digest
from shared_computation.patch import random_shift
from shared_computation.selective import QUERIES, Assay, project

OLD = (0.7, 0.85, 1.0)
NEW = (0.75, 0.8, 1.1)


def omit(bases, lang):
    other = [key for key in LANGS if key != lang]
    lines = []
    for i in range(4):
        rows = []
        for l in other:
            x = projection(bases[l], l)[1][:, i].double()
            rows.append(F.normalize(bases[l][x > 0].double(), dim=1) * x[x > 0, None])
        _, s, v = torch.linalg.svd(torch.cat(rows), full_matrices=False)
        if s[0] - s[1] < 1e-8:
            raise ValueError("Degenerate direction")
        lines.append(v[0])
    return torch.stack(lines).float()


def metrics(rows, lang, arm, gain, split):
    g, _ = observer_frame(rows)
    summary = summarize(rows)
    summary["hits"] = int(g.strict.sum())
    record = {
        "language": lang,
        "split": split,
        "arm": arm,
        "gain": gain,
        "eligible": int(g.valid.sum()),
        "wins": int(g.strict.sum()),
        "joint": int((g.strict & g.joint).sum()),
        "add": int((g.strict & ~g.visible).sum()),
        "remove": int((g.strict & g.visible).sum()),
        "all_target": summary["all_hits"],
        "n": len(g),
        "mean_norm": float(g.patch_norm.mean()),
        "candidate": passes(summary),
        **summary["preserved"],
    }
    return record, summary


def select(records):
    candidates = [r for r in records if r["candidate"]]
    return (
        min(candidates, key=lambda r: (-r["joint"], r["gain"]))["gain"]
        if candidates
        else None
    )


def read_grid(folder, lang, arm, gain, split):
    rows = read(folder, f"{arm}_[0-9]*.json")
    if len(rows) != 448:
        raise ValueError("Incomplete panel")
    return metrics(rows, lang, arm, gain, split)


@torch.no_grad()
def main():
    parser = options()
    parser.add_argument("--calibration", type=Path, default=Path("runs/calibration"))
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    calibrated, bases, _, _ = load(args, cfg)
    old = args.calibration
    dev = development_panel(30)
    fresh = replay_challenge(args.calibration)
    info = {
        "calibration": fingerprint(old / "status.json"),
        "dev": digest(dev),
        "fresh": digest(fresh),
        "bases": {lang: fingerprint(args.bases / lang / "basis.pt") for lang in LANGS},
        "old": list(OLD),
        "new": list(NEW),
    }
    status = start(
        args,
        cfg,
        [
            Path(__file__).with_name(f)
            for f in (
                "qwen_gain.py",
                "calibration.py",
                "component_study.py",
                "transport.py",
                "transport_report.py",
            )
        ],
        info,
    )
    status["reason"] = (
        "Exploratory gain search on previously inspected development data"
    )
    tok = model.tokenizer(cfg)
    net = model.load(cfg)
    table = []
    for lang in LANGS:
        started = perf_counter()
        folder = args.out / lang
        basis, mixing = projection(bases[lang].to(net.device), lang)
        task = Assay(net, tok, dev, lang, QUERIES)
        grid = []
        for scale in OLD + NEW:
            arm = f"scale{scale}"
            directory = old / lang / "dev" if scale in OLD else folder / "dev"
            if scale in NEW:

                def shift(keys, i, task=task, scale=scale, basis=basis):
                    return scale * project(task.delta(keys), basis)

                evaluate(task, lang, directory, arm, shift)
            rows = read(directory, f"{arm}_[0-9]*.json")
            if len(rows) != len(task.keys):
                raise ValueError("Missing scale")
            for r in rows:
                key = r["world_id"], r["visible"], r["query"]
                if (
                    r["clean_logits"] != task.clean[key]["logits"]
                    or r["prompt_checksum"] != task.data[key]["prompt_checksum"]
                ):
                    raise ValueError("Calibration prompt or clean logits changed")
            rec, _ = metrics(rows, lang, arm, scale, "select")
            grid.append(rec)
        table.extend(grid)
        chosen = select(grid)
        print(lang, chosen, flush=True)
        if chosen is None:
            raise ValueError("No qualified gain")
        peer = omit(bases, lang)
        atomic(folder / "peer.pt", peer)
        peer = peer.to(net.device)
        task = Assay(net, tok, fresh, lang, QUERIES)
        ops = {}
        for i in range(0, len(task.keys), 32):
            keys = task.keys[i : i + 32 : 4]
            base = project(task.delta(keys), basis)
            dx = chosen * base
            fixed = calibrated[lang] * base
            shared, _ = decompose(fixed, peer, mixing)
            if (norm(shared) < 1e-6).any():
                raise ValueError("Zero component")
            ops[i] = {
                "selected": dx,
                "reverse": -dx,
                "random": random_shift(
                    dx, torch.Generator(device=net.device).manual_seed(30 + i)
                ),
                "peer": shared,
                "peer_matched": shared * (norm(fixed) / norm(shared))[:, None, None],
            }
        arms = {}
        for arm in ops[0]:

            def shift(keys, i, arm=arm, ops=ops):
                return ops[i][arm].repeat_interleave(4, dim=0)

            evaluate(task, lang, folder / "fresh", arm, shift)
            scale = calibrated[lang] if arm.startswith("peer") else chosen
            rec, stat = read_grid(folder / "fresh", lang, arm, scale, "check")
            table.append(rec)
            arms[arm] = stat
            print(lang, arm, rec["wins"], rec["eligible"], flush=True)
        status["results"][lang] = {
            "selected": chosen,
            "passes_check": passes(arms["selected"], [arms["reverse"], arms["random"]]),
            "arms": arms,
            "seconds": perf_counter() - started,
            "peak": torch.cuda.max_memory_allocated(),
        }
        atomic(args.out / "curve.csv", pd.DataFrame(table).to_csv(index=False))
        save(args.out / "status.json", status)
    status["complete"] = True
    save(args.out / "status.json", status)


if __name__ == "__main__":
    main()
