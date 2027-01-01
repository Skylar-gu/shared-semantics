"""Does replacing the scalar read by the English probe change an answer?"""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM

from experiments import apertus, proposal, proposal_probes, stage_early
from shared_computation import cache, model
from shared_computation.cli import check_run, digest, preflight
from shared_computation.score import score

BLOCK = 15


def donor_text(lang, index, seen):
    a, b = ("Iris", "Omar") if index % 2 else ("Omar", "Iris")
    cue = proposal.CUES[lang][0][int(seen)]
    if lang == "en":
        item = ("the stamp", "the book", "the pen", "the ball")[index // 2 % 4]
        old, new = ("blue", "green") if index // 8 % 2 else ("green", "blue")
        return f"{a} and {b} both know that {item} is in the {old} box. {b} moves {item} to the {new} box. {a} {cue} this move."
    if lang != "fr":
        raise ValueError(lang)
    item = ("le timbre", "le livre", "le stylo", "le ballon")[index // 2 % 4]
    old, new = ("bleue", "verte") if index // 8 % 2 else ("verte", "bleue")
    return f"{a} et {b} savent que {item} est dans la boîte {old}. {b} déplace {item} dans la boîte {new}. {a} {cue} ce déplacement."


def axis(features, target):
    z = features.double() - features.double().mean(0)
    z /= z.square().sum(1).mean().sqrt()
    alpha = torch.linalg.solve(
        z @ z.T + 0.1 * torch.eye(len(z), dtype=z.dtype), target.double() * 2 - 1
    )
    w = z.T @ alpha
    return (w / w.norm()).float()


def capture(net, tok, rows):
    saved = []

    def hook(module, args, output):
        h = output[0] if isinstance(output, tuple) else output
        saved.append(h[:, -1].float().cpu())

    with net.model.layers[BLOCK].register_forward_hook(hook):
        for i in range(0, len(rows), 32):
            net(**model.inputs(rows[i : i + 32], tok, net.device), logits_to_keep=1)
    return torch.cat(saved)


def after_question(net, tok, stories, out):
    # Reuse the exact observer completion generator, including for fit stories.
    rows = [
        r
        for r in proposal.prompts([dict(s, split="dev") for s in stories])
        if r["query"] == "observer" and r["template"] != "two"
    ]
    if len(rows) != len(stories):
        raise ValueError("Missing completion")
    for s, r in zip(stories, rows, strict=True):
        if not r["text"].startswith(s["text"]) or s["world_id"] != r["world_id"]:
            raise ValueError("Prompt alignment")
        r["split"] = s["split"]
    proposal.encode(tok, rows)
    x = capture(net, tok, rows)
    table = pd.DataFrame(rows)
    train = table.split.eq("fit").to_numpy()
    results = []
    for label in ["visible", "observer", "physical"]:
        y = torch.tensor(table[label].to_numpy())
        w = axis(x[train], y[train])
        ok = (((x - x[train].mean(0)) @ w > 0) == y).numpy()
        for (lang, template), g in table[~train].groupby(["language", "template"]):
            results.append(
                {
                    "language": lang,
                    "template": template,
                    "label": label,
                    "correct": int(ok[g.index].sum()),
                    "n": len(g),
                    "both": int(
                        g.assign(ok=ok[g.index]).groupby("world_id").ok.all().sum()
                    ),
                }
            )
    cache.atomic(out / "after.csv", pd.DataFrame(results).to_csv(index=False))


def intervention(h, w, donor, random, arm):
    diff = donor - h.float() @ w
    direction = random if arm == "random" else w
    return (h.float() + diff[:, None] * direction).to(h.dtype)


def exchange(net, tok, stories, questions, w, out):
    donors = [
        {"text": donor_text(lang, i, v), "key": (lang, i, v)}
        for lang in ["en", "fr"]
        for i in range(16)
        for v in [False, True]
    ]
    proposal.encode(tok, donors)
    projections = capture(net, tok, donors) @ w
    lookup = {r["key"]: p.item() for r, p in zip(donors, projections, strict=True)}
    prefixes = {r["render_id"]: r["ids"] for r in stories}
    rows = [
        q
        for q in questions
        if q["language"] in ("en", "fr") and q["template"] == "explicit"
    ]
    for r in rows:
        prefix = prefixes[r["render_id"].rsplit("-", 2)[0]]
        if r["ids"][: len(prefix)] != prefix:
            raise ValueError("Unstable story boundary")
        r["position"] = len(prefix) - 1 - len(r["ids"])
    random = torch.randn(w.shape, generator=torch.Generator().manual_seed(30))
    random -= (random @ w) * w
    random = (random / random.norm()).to(net.device)
    w = w.to(net.device)
    records = []
    for arm in ["clean", "swap", "same", "random"]:
        for i in range(0, len(rows), 32):
            batch = rows[i : i + 32]
            path = out / f"{arm}-{i:04d}.json"
            if not path.exists():
                pos = [r["position"] for r in batch]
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

                def hook(module, args, output, pos=pos, donor=donor, arm=arm):
                    h = output[0] if isinstance(output, tuple) else output
                    idx = (list(range(len(pos))), pos)
                    if arm != "clean":
                        h[idx] = intervention(h[idx], w, donor, random, arm)

                with net.model.layers[BLOCK].register_forward_hook(hook):
                    logits = net(
                        **model.inputs(batch, tok, net.device), logits_to_keep=1
                    ).logits[:, -1]
                cache.save(
                    path,
                    [
                        {
                            **{
                                k: r[k]
                                for k in (
                                    "world_id",
                                    "render_id",
                                    "visible",
                                    "language",
                                    "query",
                                    "gold",
                                )
                            },
                            **s,
                            "arm": arm,
                        }
                        for r, s in zip(batch, score(batch, logits), strict=True)
                    ],
                )
            saved = json.loads(path.read_text())
            if [r["render_id"] for r in saved] != [r["render_id"] for r in batch]:
                raise ValueError("Prompt IDs")
            records.extend(saved)
    return pd.DataFrame(records)


def summarize(table):
    results = []
    for lang, g in table.groupby("language"):
        p = g.pivot(
            index=["world_id", "visible", "query"], columns="arm", values="pred"
        )
        clean = (
            g[g.arm == "clean"]
            .set_index(["world_id", "visible", "query"])
            .correct.unstack()
            .sort_index()
        )
        pair = clean.observer.groupby(level=0).transform("all")
        for arm in ["swap", "same", "random"]:
            changed = p[arm].ne(p.clean).unstack().sort_index()
            if len(changed) != 192 or not changed.index.equals(clean.index):
                raise ValueError("Incomplete panel")
            seen = changed.index.get_level_values("visible")
            results.append(
                {
                    "language": lang,
                    "arm": arm,
                    "clean": int(clean.observer.sum()),
                    "eligible": int(pair.sum()),
                    "flips": int((changed.observer & pair).sum()),
                    "from_seen": int((changed.observer & pair & seen).sum()),
                    "from_missed": int((changed.observer & pair & ~seen).sum()),
                    "preserved_mover": int((~changed.mover).sum()),
                    "preserved_physical": int((~changed.physical).sum()),
                    "joint": int(
                        (
                            changed.observer & pair & ~changed.mover & ~changed.physical
                        ).sum()
                    ),
                }
            )
    return pd.DataFrame(results)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", choices=["early", "apertus"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    group = stage_early if args.checkpoint == "early" else apertus
    folder = Path("runs") / f"proposal-{args.checkpoint}"
    meta = json.loads((folder / "manifest.json").read_text())
    status = json.loads((folder / "status.json").read_text())
    tok = group.tokenizer()
    stories, questions = proposal.prepare(tok)
    if (
        digest(meta) != status["manifest"]
        or meta["revision"] != group.REV
        or meta["stories"] != digest(stories)
        or meta["questions"] != digest(questions)
    ):
        raise ValueError("Run mismatch")
    group.verify_snapshot()
    manifest = {
        "parent": meta,
        "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "block": BLOCK,
    }
    check_run(args.out, manifest, args.resume)
    if not (args.out / "environment.json").exists():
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
    after_question(net, tok, stories, args.out)
    screens = status["behavior"]["screens"]
    if all(screens[lang + "-explicit"] for lang in ["en", "fr"]):
        table, x, layers = proposal_probes.load(folder)
        proposal_probes.validate(table)
        train = table.split.eq("fit").to_numpy()
        w = axis(
            x[train, layers.index(BLOCK)], torch.tensor(table.visible.to_numpy()[train])
        )
        results = summarize(exchange(net, tok, stories, questions, w, args.out))
        cache.atomic(args.out / "within.csv", results.to_csv(index=False))
        print(results)
    cache.save(
        args.out / "status.json",
        {"manifest": digest(manifest), "screens": screens, "passed": None},
    )


if __name__ == "__main__":
    main()
