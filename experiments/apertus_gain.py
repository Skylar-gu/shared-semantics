"""15T Apertus, strict paired outcomes along the original block-15 readout."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from transformers import AutoModelForCausalLM

from experiments import apertus, proposal, proposal_probes
from experiments import proposal_exchange as swap
from shared_computation import cache, model
from shared_computation.cli import check_run, digest, preflight
from shared_computation.score import score

GAINS = (0.5, 1, 2, 4, 8, 16)
ARMS = (
    [("clean", 0)]
    + [(kind, g) for g in GAINS for kind in ("swap", "random")]
    + [("same", 16), ("reverse", 16)]
)


def load_net():
    return (
        AutoModelForCausalLM.from_pretrained(
            apertus.DEST,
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


def gain_edit(h, w, donor, random, arm, gain):
    direction = random if arm == "random" else w
    scale = -gain if arm == "reverse" else gain
    return (h.float() + scale * (donor - h.float() @ w)[:, None] * direction).to(
        h.dtype
    )


def summarize(table):
    keys = ["language", "world_id", "visible", "query"]
    clean = table[table.arm == "clean"].set_index(keys)
    if not clean.index.is_unique:
        raise ValueError("Duplicate clean row")
    outputs = []
    for (arm, gain), group in table.groupby(["arm", "gain"]):
        g = group.set_index(keys)
        if not g.index.is_unique or not g.index.sort_values().equals(
            clean.index.sort_values()
        ):
            raise ValueError("Unpaired arm")
        g = g.reindex(clean.index)
        if not g.gold.equals(clean.gold):
            raise ValueError("Changed gold")
        obs = clean.correct.unstack().observer
        eligible = obs.groupby(level=[0, 1]).transform("all")
        stable = g.pred.eq(clean.pred).unstack()
        margins = g.margin.unstack()
        cases = pd.DataFrame(
            {
                "eligible": eligible,
                "mover": stable.mover,
                "physical": stable.physical,
                "win": margins.observer.lt(0),
                "tie": margins.observer.eq(0),
                "toward": clean.margin.unstack().observer - margins.observer,
                "outside": g.outside.unstack().observer,
                "norm": g.norm.unstack().observer,
            }
        ).reset_index()
        for lang, d in cases.groupby("language"):
            held = (d.world_id.str[-3:].astype(int) // 16) % 2 == 1
            for split, c in [("select", d[~held]), ("check", d[held]), ("all", d)]:
                e = c[c.eligible]
                outputs.append(
                    {
                        "language": lang,
                        "split": split,
                        "arm": arm,
                        "gain": gain,
                        "n": len(c),
                        "eligible": len(e),
                        "wins": e.win.sum(),
                        "ties": e.tie.sum(),
                        "both_wins": e.groupby("world_id").win.all().sum(),
                        "add": (e.win & ~e.visible).sum(),
                        "remove": (e.win & e.visible).sum(),
                        "all_target": c.win.sum(),
                        "joint": (e.win & e.mover & e.physical).sum(),
                        "mover": c.mover.sum(),
                        "physical": c.physical.sum(),
                        "margin_shift": e.toward.mean(),
                        "outside": c.outside.mean(),
                        "mean_norm": c.norm.mean(),
                    }
                )
    return pd.DataFrame(outputs)


def select(tab):
    selected = {}
    for lang, g in tab[tab.split == "select"].groupby("language"):
        random = g[g.arm == "random"].set_index("gain")
        good = [
            r
            for r in g[g.arm == "swap"].itertuples()
            if r.eligible > 0
            and r.wins >= 0.7 * r.eligible
            and min(r.mover, r.physical) >= 0.9 * r.n
            and r.wins - random.loc[r.gain, "wins"] >= 0.30 * r.eligible
        ]
        selected[lang] = (
            float(max(good, key=lambda r: (r.joint, -r.gain)).gain) if good else None
        )
    return selected


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    base = Path("runs/exchange-apertus")
    parent = json.loads((base / "manifest.json").read_text())
    tok = apertus.tokenizer()
    stories, questions = proposal.prepare(tok)
    if (
        digest(parent) != json.loads((base / "status.json").read_text())["manifest"]
        or parent["parent"]["questions"] != digest(questions)
        or parent["parent"]["revision"] != apertus.REV
        or parent["source"]
        != hashlib.sha256(Path(swap.__file__).read_bytes()).hexdigest()
    ):
        raise ValueError("Parent mismatch")
    manifest = {
        "parent": parent,
        "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "arms": [list(a) for a in ARMS],
    }
    check_run(args.out, manifest, args.resume)
    if not (args.out / "environment.json").exists():
        preflight(args.out)
    apertus.verify_snapshot()
    net = load_net()
    t, x, layers = proposal_probes.load(Path("runs/proposal-apertus"))
    proposal_probes.validate(t)
    train = t.split.eq("fit").to_numpy(copy=True)
    f = x[train, layers.index(swap.BLOCK)].float()
    w = swap.axis(f, torch.tensor(t.visible.to_numpy()[train]))
    threshold = (f.mean(0) @ w).item()
    donors = [
        {"text": swap.donor_text(lang, i, v), "key": (lang, i, v)}
        for lang in ["en", "fr"]
        for i in range(16)
        for v in [False, True]
    ]
    proposal.encode(tok, donors)
    projections = swap.capture(net, tok, donors) @ w
    lookup = {r["key"]: p.item() for r, p in zip(donors, projections, strict=True)}
    prefixes = {r["render_id"]: r["ids"] for r in stories}
    rows = [
        r
        for r in questions
        if r["language"] in ("en", "fr") and r["template"] == "explicit"
    ]
    for r in rows:
        prefix = prefixes[r["render_id"].rsplit("-", 2)[0]]
        if r["ids"][: len(prefix)] != prefix:
            raise ValueError("Story boundary")
        r["pos"] = len(prefix) - 1 - len(r["ids"])
    random = torch.randn(w.shape, generator=torch.Generator().manual_seed(30))
    random -= (random @ w) * w
    random = (random / random.norm()).to(net.device)
    w = w.to(net.device)
    frames = []
    start = perf_counter()
    for arm, gain in ARMS:
        shard = args.out / f"{arm}-{gain}.parquet"
        if not shard.exists():
            records = []
            for i in range(0, len(rows), 32):
                batch = rows[i : i + 32]
                prev = (
                    json.loads((base / f"{arm}-{i:04d}.json").read_text())
                    if gain in (0, 1)
                    else None
                )
                pos = [r["pos"] for r in batch]
                donor = torch.tensor(
                    [
                        lookup[
                            r["language"],
                            int(r["world_id"][-3:]) % 16,
                            r["visible"] == (arm == "same"),
                        ]
                        for r in batch
                    ],
                    device=net.device,
                )
                coords = []

                def hook(
                    module,
                    args,
                    output,
                    pos=pos,
                    donor=donor,
                    arm=arm,
                    gain=gain,
                    coords=coords,
                ):
                    h = output[0] if isinstance(output, tuple) else output
                    idx = (list(range(len(pos))), pos)
                    before = h[idx]
                    h[idx] = gain_edit(before, w, donor, random, arm, gain)
                    coords.extend(
                        torch.stack(
                            [
                                before.float() @ w - threshold,
                                donor - threshold,
                                h[idx].float() @ w - threshold,
                                (h[idx].float() - before.float()).norm(dim=-1),
                            ],
                            1,
                        ).tolist()
                    )

                with net.model.layers[swap.BLOCK].register_forward_hook(hook):
                    logits = net(
                        **model.inputs(batch, tok, net.device), logits_to_keep=1
                    ).logits[:, -1]
                for j, (r, s, c) in enumerate(
                    zip(batch, score(batch, logits), coords, strict=True)
                ):
                    if prev is not None and (
                        r["render_id"] != prev[j]["render_id"]
                        or s["logits"] != prev[j]["logits"]
                    ):
                        raise ValueError(f"Replay mismatch: {arm} {i} {j}")
                    records.append(
                        {
                            **{
                                k: r[k]
                                for k in (
                                    "world_id",
                                    "visible",
                                    "render_id",
                                    "gold",
                                    "query",
                                    "language",
                                )
                            },
                            **s,
                            "arm": arm,
                            "gain": gain,
                            "before": c[0],
                            "donor": c[1],
                            "after": c[2],
                            "norm": c[3],
                        }
                    )
            pd.DataFrame(records).to_parquet(shard.with_suffix(".tmp"), index=False)
            shard.with_suffix(".tmp").replace(shard)
        frame = pd.read_parquet(shard)
        if frame.render_id.tolist() != [r["render_id"] for r in rows]:
            raise ValueError("Shard order")
        frames.append(frame)
        print(arm, gain, round(perf_counter() - start, 1), flush=True)
    tab = summarize(pd.concat(frames, ignore_index=True))
    cache.atomic(args.out / "curve.csv", tab.to_csv(index=False))
    cache.save(
        args.out / "status.json",
        {
            "manifest": digest(manifest),
            "selected": select(tab),
            "passed": None,
            "purpose": "development only",
            "rows": sum(map(len, frames)),
            "peak": torch.cuda.max_memory_allocated(),
            "seconds": perf_counter() - start,
        },
    )


if __name__ == "__main__":
    main()
