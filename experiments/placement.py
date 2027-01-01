"""Seven additional layouts matched to the archived monolingual study."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml
from prompt_screen import MONOLINGUAL_CHAT, panel

from shared_computation import model
from shared_computation.cache import save
from shared_computation.cli import check_run, digest, preflight
from shared_computation.language_screen import behavior
from shared_computation.placement import rearrange

BASE = Path("runs/mono-prompts-74")


def panels():
    rows = list(panel(True))
    old = json.loads((BASE / "manifest.json").read_text())
    assert digest(rows) == old["rows"] and old["chat_template"] == MONOLINGUAL_CHAT
    targets = {}
    for r in rows:
        key = tuple(r[k] for k in ("world_id", "language", "query", "visible"))
        if r["template"] == "local":
            targets[key] = r
            yield rearrange(r, None, "repeat_control")
        elif r["template"] in ("fewshot", "reverse"):
            for layout in ("between", "after", "repeat"):
                yield rearrange(targets[key], r, layout)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    old = json.loads((BASE / "manifest.json").read_text())
    assert old["config"] == cfg and old["model"] == model.source(cfg)
    rows = list(panels())
    tok = model.tokenizer(cfg)
    tok.chat_template = MONOLINGUAL_CHAT
    files = [
        Path(__file__),
        Path("experiments/prompt_screen.py"),
        *[
            Path(model.__file__).parent / (name + ".py")
            for name in (
                "model",
                "placement",
                "score",
                "language_screen",
                "prompt_panel",
                "splits",
                "render",
                "african",
            )
        ],
    ]
    manifest = {
        "base": digest(old),
        "config": cfg,
        "model": model.source(cfg),
        "rows": digest(rows),
        "chat_template": MONOLINGUAL_CHAT,
        "sources": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }
    check_run(args.out, manifest, args.resume)
    preflight(args.out)
    result = behavior(model.load(cfg), tok, rows, "screen", args.out, token_limit=2048)
    save(args.out / "status.json", result)


if __name__ == "__main__":
    main()
