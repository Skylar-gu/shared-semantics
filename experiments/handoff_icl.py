"""Re-evaluate the exact archived color prompts under a 3 x 2 design."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import yaml

from scripts.audit_prior import audit
from shared_computation import handoff_prompts as hp
from shared_computation import model
from shared_computation.cache import save
from shared_computation.cli import check_run, preflight


def encode(rows, tok):
    chats = tok.apply_chat_template(
        [[{"role": "user", "content": r["text"]}] for r in rows],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tok(chats, add_special_tokens=False).input_ids
    for r, s, t in zip(rows, chats, ids, strict=True):
        if len(t) > 1024:
            raise ValueError(r["render_id"])
        r.update(ids=t, tokens=len(t))


def candidates(tok, lang):
    groups = []
    for c in hp.COLORS[lang]:
        forms = [c] if lang == "zh" else [c, c.capitalize(), " " + c]
        groups.append(
            sorted({tok.encode(x, add_special_tokens=False)[0] for x in forms})
        )
    assert len(set().union(*groups)) == sum(map(len, groups))
    return groups


def evaluate(batch, logits, groups):
    top = logits.argmax(-1).tolist()
    results = []
    for j, r in enumerate(batch):
        ids = [groups[r["lang"]][b] for b in r["boxes"]]
        values = [max(logits[j, g].tolist()) for g in ids]
        pred = r["boxes"][values.index(max(values))]
        valid = [token for group in ids for token in group]
        results.append(
            dict(
                {k: v for k, v in r.items() if k != "ids"},
                pred=pred,
                logits=values,
                top=top[j],
                free=top[j] in groups[r["lang"]][r["gold"]],
                outside=max(0.0, 1 - logits[j, valid].exp().sum().item()),
            )
        )
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=30)
    a = parser.parse_args()
    prior = audit(a.archive)
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    tok = model.tokenizer(cfg)
    rows = list(hp.records(a.archive))
    assert len({r["render_id"] for r in rows}) == len(rows) == 6912
    for i in range(0, len(rows), 128):
        encode(rows[i : i + 128], tok)
    rows.sort(key=lambda r: (r["shots"], r["tokens"]))
    groups = {l: candidates(tok, l) for l in hp.COLORS}
    manifest = {
        "config": cfg,
        "seed": a.seed,
        "model": model.source(cfg),
        "archive": prior["sha256"],
        "inputs": hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
        "groups": groups,
        "source": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), Path(hp.__file__), Path(model.__file__))
        },
    }
    check_run(a.out, manifest, a.resume)
    save(a.out / "audit.json", prior)
    print(
        "Lengths",
        rows[0]["tokens"],
        max(r["tokens"] for r in rows),
        sum(r["tokens"] for r in rows),
    )
    while torch.cuda.mem_get_info()[0] < 40 * 1024**3:
        time.sleep(10)
    if not (a.out / "environment.json").exists():
        preflight(a.out)
    net = model.load(cfg)
    start = time.monotonic()
    i = 0
    while i < len(rows):
        batch = rows[
            i : i
            + (
                2
                if i == 0
                else min(32, 10000 // rows[min(i + 31, len(rows) - 1)]["tokens"])
            )
        ]
        path = a.out / f"batch-{i:04d}.json"
        if not path.exists():
            logits = (
                net(**model.inputs(batch, tok, net.device), logits_to_keep=1)
                .logits[:, -1]
                .float()
            )
            save(path, evaluate(batch, logits.log_softmax(-1).cpu(), groups))
        if i == 0 or i // 400 != (i + len(batch)) // 400:
            print(
                i, round(time.monotonic() - start, 1), torch.cuda.max_memory_reserved()
            )
        i += len(batch)
    save(
        a.out / "status.json",
        {
            "n": i,
            "path": "batch-*.json",
            "inputs": manifest["inputs"],
            "seconds": time.monotonic() - start,
            "allocated": torch.cuda.max_memory_allocated(),
            "reserved": torch.cuda.max_memory_reserved(),
            "passed": None,
            "reason": "Exploratory archived pilot. See paired analysis.",
        },
    )


if __name__ == "__main__":
    main()
