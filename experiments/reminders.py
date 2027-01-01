"""One more instruction in the original language and Mandarin referent controls."""

import argparse
from hashlib import sha256
from pathlib import Path

import yaml

from shared_computation import african, mandarin, model
from shared_computation.cache import save
from shared_computation.cli import check_run, digest, preflight
from shared_computation.language_screen import behavior


def edited(r, name, text):
    return {
        **r,
        "template": name,
        "text": text,
        "render_id": r["render_id"] + "-" + name,
        "prompt_checksum": sha256(text.encode()).hexdigest(),
    }


def panels(seed):
    for r in african.panel(seed):
        if r["query"] in ("observer", "physical"):
            first = r["text"].splitlines()[0]
            instruction = first.split(". ")[-1]
            if instruction == first:
                raise ValueError("No instruction boundary")
            yield edited(r, "repeat", r["text"] + "\n" + instruction)
    for r in mandarin.single(seed)[2]:
        if (r["template"], r["query"]) != ("equal", "visibility"):
            continue

        def piece(role, row=r):
            return row["text"][slice(*row["spans"][role])]

        original = "看到最后一次移动了吗？"
        if r["text"].count(original) != 1:
            raise ValueError("Missing Mandarin question")
        for stem, verb in [("dao", "看到"), ("jian", "看见")]:
            for kind, ref in [
                ("last", "最后一次移动"),
                ("this", "这次移动"),
                ("named", piece("mover") + "移动" + piece("object") + "的过程"),
            ]:
                text = r["text"].replace(original, verb + ref + "了吗？")
                yield edited(r, stem + "-" + kind, text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=30)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    rows = list(panels(args.seed))
    manifest = {
        "config": cfg,
        "seed": args.seed,
        "model": model.source(cfg),
        "source": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__), *Path(model.__file__).parent.glob("*.py")]
        },
        "rows": digest(rows),
    }
    check_run(args.out, manifest, args.resume)
    if not (args.out / "environment.json").exists():
        preflight(args.out)
    tok = model.tokenizer(cfg)
    net = model.load(cfg)
    result = behavior(net, tok, rows, "reminders", args.out)
    save(args.out / "status.json", {"manifest": digest(manifest), "reminders": result})


if __name__ == "__main__":
    main()
