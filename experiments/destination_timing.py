"""Insert a destination edit before the independently calibrated visibility edit."""

import json
from contextlib import ExitStack
from pathlib import Path

import factorial
import torch
import yaml
from calibration import fingerprint, load_basis, options, start
from transport import load_gate

from shared_computation import model
from shared_computation.cache import capture, save
from shared_computation.clause import development_panel
from shared_computation.cli import digest
from shared_computation.patch import at_positions, random_shift
from shared_computation.pilot import clock, profile
from shared_computation.render import render
from shared_computation.score import score
from shared_computation.selective import QUERIES, Assay, project

LAYERS = (4, 12)


def difference(features, widths):
    """Match the first changed token to event-end, zeroing leading padding."""
    if len(features) != 2 * len(widths) or not all(
        0 < w <= features.shape[1] for w in widths
    ):
        raise ValueError("Invalid span")
    a, b = features.float().chunk(2)
    dx = b - a
    for i, w in enumerate(widths):
        dx[i, :-w] = 0
    return dx


def forward(task, keys, block, d, v):
    rows = [task.data[k] for k in keys]
    with ExitStack() as stack:
        for i, site in enumerate(task.sites):

            def edit(h, delta=d[:, i]):
                return (h.float() + delta).to(h.dtype)

            stack.enter_context(
                at_positions(
                    task.net.model.layers[block], model.positions(rows, site), edit
                )
            )
        return task.forward(keys, v)


def save_scores(shard, batch, arm, logits, dx):
    for r, p, norm in zip(
        shard, score(batch, logits), dx.flatten(1).norm(dim=1).tolist(), strict=True
    ):
        p.pop("correct")
        p.pop("margin")
        r["outcomes"][arm] = {**p, "destination_norm": norm}


def test_language(net, tok, lang, original, alternate, basis, scale, out, prior):
    folder = out / lang
    folder.mkdir(exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    begin = clock()
    base = Assay(net, tok, original, lang, QUERIES)
    alt = Assay(net, tok, alternate, lang, QUERIES)
    if base.keys[: len(alt.keys)] != alt.keys or len(base.sites) != len(basis):
        raise ValueError("Base changed")
    widths = factorial.prepare_sites(base, alt)
    tokens = sum(r["tokens"] for t in (base, alt) for r in t.data.values())
    trials = {l: [] for l in LAYERS}
    for i in range(0, len(alt.keys), 32):
        keys = alt.keys[i : i + 32]
        old = json.loads((prior / lang / f"batch_{i:03}.json").read_text())
        labels = [factorial.label(base, alt, k) for k in keys]
        if any(
            {k: r[k] for k in label} != label
            for r, label in zip(old, labels, strict=True)
        ):
            raise ValueError("Clean baseline mismatch")
        path = folder / f"batch_{i:03}.json"
        if not path.exists():
            batch = [base.data[k] for k in keys]
            first = keys[::4]
            prefixes = [t.data[k] for t in (base, alt) for k in first]
            with capture(net, prefixes, LAYERS, base.sites) as features:
                net(**model.inputs(prefixes, tok, net.device), logits_to_keep=1)
            tokens += sum(r["tokens"] for r in prefixes)
            v = torch.zeros(
                len(keys), len(base.sites), basis.shape[1], device=net.device
            )
            v[:, -len(basis) :] = scale * project(
                base.delta(first), basis
            ).repeat_interleave(4, dim=0)
            zero = torch.zeros_like(v)
            init = [{**entry, "outcomes": {}} for entry in labels]
            for arm, x in [("visibility", v), ("zero", zero)]:
                save_scores(init, batch, arm, base.forward(keys, x), zero)
                if any(
                    a["outcomes"][arm]["pred"] != b["outcomes"][arm]["pred"]
                    for a, b in zip(init, old, strict=True)
                ):
                    raise ValueError("No-op or visibility shift changed")
            result = {}
            for layer, x in zip(LAYERS, features, strict=True):
                d = difference(x, [widths[w, b] for w, b, _ in first])
                random = random_shift(
                    d, torch.Generator(device=d.device).manual_seed(30 + i)
                )
                shard = [{**r, "outcomes": r["outcomes"].copy()} for r in init]
                for arm, x, y in [
                    ("destination", d, zero),
                    ("joint", d, v),
                    ("random", random, v),
                    ("random_d", random, zero),
                ]:
                    delta = x.repeat_interleave(4, dim=0)
                    save_scores(
                        shard, batch, arm, forward(base, keys, layer, delta, y), delta
                    )
                result[str(layer)] = shard
            tokens += (2 + 4 * len(LAYERS)) * sum(r["tokens"] for r in batch)
            save(path, result)
        data = json.loads(path.read_text())
        for layer in LAYERS:
            batch_records = data[str(layer)]
            if any(
                {k: r[k] for k in label} != label
                for r, label in zip(batch_records, labels, strict=True)
            ):
                raise ValueError("Incompatible shard")
            trials[layer].extend(batch_records)
    result = {"profile": profile(begin, tokens)}
    for l, records in trials.items():
        real = factorial.summarize(records)
        random = factorial.summarize(
            [
                {
                    **r,
                    "outcomes": {
                        **r["outcomes"],
                        "destination": r["outcomes"]["random_d"],
                        "joint": r["outcomes"]["random"],
                    },
                }
                for r in records
            ]
        )
        result[str(l)] = {"measured": real, "sham": random}
        print(lang, l, real["interaction"], real["joint_selective"], flush=True)
    return result


@torch.no_grad()
def main():
    args = options().parse_args()
    prior = Path("runs/mechanism/factorial")
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    scales = load_gate(Path("runs/calibration"), args.bases)
    tok = model.tokenizer(cfg)
    worlds, matches, rows = development_panel(30)
    langs = json.loads(Path("runs/calibration/status.json").read_text())["qualified"]
    changed = factorial.select(worlds, tok, langs, 30)
    recipients = {w["world_id"]: matches[w["world_id"]] for w in changed}
    alt = [
        render(w, l, "explicit", q, v)
        for w in changed
        for l in langs
        for v in (False, True)
        for q in QUERIES
    ]
    for r in alt:
        r["render_id"] += "-alternate"
    if digest(alt) != json.loads((prior / "manifest.json").read_text())["panel"]:
        raise ValueError("Changed original sample")
    paths = [
        Path(__file__).with_name(k)
        for k in (
            "destination_timing.py",
            "calibration.py",
            "transport.py",
            "factorial.py",
        )
    ]
    status = start(
        args,
        cfg,
        paths,
        {
            "prior": fingerprint(prior / "summary.json"),
            "scales": scales,
            "layers": list(LAYERS),
        },
    )
    net = model.load(cfg)
    for l in langs:
        basis = load_basis(args.bases, l, cfg).to(net.device)
        status["results"][l] = test_language(
            net,
            tok,
            l,
            (worlds, recipients | matches, rows),
            (changed, recipients, alt),
            basis,
            scales[l],
            args.out,
            prior,
        )
        save(args.out / "status.json", status)
    status["reason"] = (
        "Timing control using within-story destinations on 24 development recipients"
    )
    save(args.out / "status.json", status)


if __name__ == "__main__":
    main()
