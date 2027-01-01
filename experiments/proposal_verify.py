"""Replay the literal swap and audit its effect on the targeted coordinate."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM

from experiments import apertus, proposal, proposal_probes
from experiments import proposal_exchange as swap
from shared_computation import cache, model
from shared_computation.cli import check_run, digest, preflight
from shared_computation.score import score


@torch.no_grad()
def main():
    folder = Path("runs/exchange-apertus")
    parent = json.loads((folder / "manifest.json").read_text())
    tok = apertus.tokenizer()
    stories, questions = proposal.prepare(tok)
    if (
        digest(parent) != json.loads((folder / "status.json").read_text())["manifest"]
        or digest(questions) != parent["parent"]["questions"]
        or parent["parent"]["revision"] != apertus.REV
        or hashlib.sha256(Path(swap.__file__).read_bytes()).hexdigest()
        != parent["source"]
    ):
        raise ValueError("Source changed")
    apertus.verify_snapshot()
    dest = Path("runs/verify-exchange")
    manifest = {
        "parent": parent,
        "audit": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    check_run(dest, manifest, False)
    preflight(dest)
    net = (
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
    w = w.to(net.device)
    prefixes = {r["render_id"]: r["ids"] for r in stories}
    rows = [
        r
        for r in questions
        if r["language"] in ("en", "fr") and r["template"] == "explicit"
    ]
    logs = []
    for i in range(0, len(rows), 32):
        batch = rows[i : i + 32]
        pos = [
            len(prefixes[r["render_id"].rsplit("-", 2)[0]]) - len(r["ids"]) - 1
            for r in batch
        ]
        donor = torch.tensor(
            [
                lookup[r["language"], int(r["world_id"][-3:]) % 16, not r["visible"]]
                for r in batch
            ],
            device=net.device,
        )
        coordinates = []

        def hook(module, args, output, pos=pos, donor=donor, coordinates=coordinates):
            h = output[0] if isinstance(output, tuple) else output
            idx = (list(range(len(pos))), pos)
            before = h[idx].float() @ w
            h[idx] = swap.intervention(h[idx], w, donor, None, "swap")
            coordinates.extend(
                (
                    torch.stack([before, donor, h[idx].float() @ w], 1) - threshold
                ).tolist()
            )

        with net.model.layers[swap.BLOCK].register_forward_hook(hook):
            logits = net(
                **model.inputs(batch, tok, net.device), logits_to_keep=1
            ).logits[:, -1]
        previous = json.loads((folder / f"swap-{i:04d}.json").read_text())
        for r, q, a, (b, d, h) in zip(
            batch, previous, score(batch, logits), coordinates, strict=True
        ):
            if r["render_id"] != q["render_id"]:
                raise ValueError("Mismatched IDs")
            logs.append(
                {
                    "language": r["language"],
                    "query": r["query"],
                    "render_id": r["render_id"],
                    "visible": r["visible"],
                    "before": b,
                    "donor": d,
                    "after": h,
                    "sign_flip": (b > 0) != (h > 0),
                    "intended": (h > 0) != r["visible"],
                    "same_prediction": a["pred"] == q["pred"],
                    "same_logits": a["logits"] == q["logits"],
                }
            )
    data = pd.DataFrame(logs)
    cache.atomic(dest / "verification.csv", data.to_csv(index=False))
    result = data.groupby(["language", "query"])[
        ["sign_flip", "intended", "same_prediction", "same_logits"]
    ].sum()
    print(result)
    cache.save(
        dest / "status.json",
        {"manifest": digest(manifest), "passed": bool(data.same_prediction.all())},
    )


if __name__ == "__main__":
    main()
