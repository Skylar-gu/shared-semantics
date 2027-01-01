"""Exploratory format sensitivity on paired one-move prompts."""

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path

import yaml

from shared_computation import african, mandarin, model
from shared_computation.cache import save
from shared_computation.cli import check_run, digest, preflight
from shared_computation.language_screen import behavior


def recode(row, codes, name, question=False, echo=False):
    head, line = row["text"].rsplit("\n", 1)
    if question:
        head = head.replace("看到最后一次移动了吗？", "有没有看到最后一次移动？")
    if echo:
        line = line.replace(": 是", ": 看到了").replace(": 否", ": 没看到")
    choices = line.split("   ")
    assert [s.split(": ")[0] for s in choices] == row["codes"]
    text = (
        head + "\n" + "   ".join(c + s[1:] for c, s in zip(codes, choices, strict=True))
    )
    return {
        **row,
        "text": text,
        "codes": list(codes),
        "code_to_index": dict(zip(codes, row["choice_order"], strict=True)),
        "gold": codes[row["codes"].index(row["gold"])],
        "template": name,
        "render_id": row["render_id"] + "-" + name,
        "prompt_checksum": sha256(text.encode()).hexdigest(),
    }


def panels(seed):
    for row in mandarin.single(seed)[2]:
        if (row["template"], row["query"]) != ("equal", "visibility"):
            continue
        for question, echo, abc in product([False, True], repeat=3):
            codes = "ABC" if abc else row["codes"]
            name = "-".join(
                [
                    "youmeiyou" if question else "ma",
                    "echo" if echo else "formal",
                    "ABC" if abc else "base",
                ]
            )
            yield recode(row, codes, name, question, echo)
    for row in african.panel(seed):
        if row["query"] in ("observer", "physical"):
            for codes in ("ABC", "DEF"):
                yield recode(row, codes, codes)
            extra = recode(row, row["codes"], "extra_en")
            extra["text"] += "\nAnswer with one option letter only."
            extra["prompt_checksum"] = sha256(extra["text"].encode()).hexdigest()
            yield extra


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
    result = behavior(net, tok, rows, "format", args.out)
    save(args.out / "status.json", {"manifest": digest(manifest), "format": result})


if __name__ == "__main__":
    main()
