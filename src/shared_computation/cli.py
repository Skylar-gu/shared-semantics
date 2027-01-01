import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import yaml

from . import generate, model, pilot
from .cache import atomic, save
from .score import encode


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def check_run(out, manifest, resume):
    dest = out / "manifest.json"
    if dest.exists():
        if not resume or json.loads(dest.read_text()) != manifest:
            raise ValueError("Existing run requires --resume and an identical manifest")
    else:
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise ValueError("Unrecognized run directory")
        save(dest, manifest)


def preflight(out):
    def shell(*cmd):
        return subprocess.check_output(cmd, text=True)

    save(
        out / "environment.json",
        {
            "git": shell("git", "rev-parse", "HEAD").strip(),
            "python": sys.version,
            "packages": {p.name: p.version for p in importlib.metadata.distributions()},
            "cuda": torch.version.cuda,
            "gpu": shell("nvidia-smi"),
            "memory": shell("free", "-b"),
            "disk": shell("df", "-B1", str(out)),
            "scheduler": subprocess.run(
                ["sh", "-c", "command -v sbatch"],
                capture_output=True,
                text=True,
                check=False,
            ).stdout,
            "device": torch.cuda.get_device_name(),
            "free": torch.cuda.mem_get_info(),
            "dtype": "bf16",
            "attention": "sdpa",
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=[
            "generate",
            "validate-data",
            "preflight",
            "benchmark",
            "behavior",
            "reproduce-causaltom",
            "localize",
            "fit-das",
            "within",
            "clause",
            "diagnose",
            "pilot",
        ],
    )
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--out", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.seed is not None:
        cfg["seed"] = args.seed
    seed = cfg["seed"]
    torch.manual_seed(seed)
    out = args.out
    rows = generate.pilot(seed)
    if (
        len({r["render_id"] for r in rows}) != 9216
        or any(
            set(cfg[key + "s"]) != {r[key] for r in rows}
            for key in ["template", "language"]
        )
        or set(cfg["queries"]) != {r["query"] for r in rows}
    ):
        raise ValueError("Unexpected pilot panel")
    manifest = {
        "config": cfg,
        "model_path": os.getenv("QWEN_PATH"),
        "inputs": digest(rows),
        "worlds": digest(generate.worlds(seed)),
        "count": len(rows),
        "code": {},
    }
    for name in [
        "world",
        "generate",
        "render",
        "model",
        "score",
        "pilot",
        "cache",
        "patch",
        "das",
        "smoke",
        "splits",
        "clause",
        "diagnose",
        "reference",
        "cli",
        "evaluate",
    ]:
        manifest["code"][name] = hashlib.sha256(
            Path(__file__).with_name(name + ".py").read_bytes()
        ).hexdigest()
    check_run(out, manifest, args.resume)
    save(out / "worlds.json", generate.worlds(seed))
    status = out / "status.json"
    progress = (
        json.loads(status.read_text())
        if status.exists()
        else {"manifest": digest(manifest), "count": len(rows)}
    )

    def mark(stage, passed, file, reason):
        progress[stage] = {"passed": passed, "path": file, "reason": reason}
        save(status, progress)

    atomic(
        out / "renders.jsonl",
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
    )
    mark("generate", True, "renders.jsonl", "96 paired worlds")
    if args.stage == "generate":
        return
    tok = model.tokenizer(cfg)
    for i in range(0, len(rows), 256):
        encode(rows[i : i + 256], tok, cfg["max_tokens"])
    mark(
        "validate-data",
        True,
        "manifest.json",
        "All continuation IDs and span positions validated",
    )
    print("Validated", len(rows), "prompts", flush=True)
    if args.stage == "validate-data":
        return
    if not (out / "environment.json").exists():
        preflight(out)
    net = model.load(cfg)
    if not (out / "benchmark.json").exists():
        save(out / "benchmark.json", pilot.benchmark(net, tok, rows, seed))
    mark("benchmark", True, "benchmark.json", "Parity and finite gradients")
    if args.stage in ("preflight", "benchmark"):
        return
    if args.stage == "within":
        from .clause import validate

        validate(net, tok, out, seed, cfg["max_tokens"])
        mark(
            "within",
            None,
            "within.json",
            "Disjoint one-move development subset, monolingual only",
        )
        return
    if args.stage == "clause":
        from .clause import run

        run(net, tok, rows, out, seed)
        mark("clause", None, "contrasts.json", "English development controls only")
        return
    if args.stage == "diagnose":
        from .diagnose import run
        from .reference import run as reference

        if not (out / "two_shot" / "reference_summary.json").exists():
            reference(net, tok, out / "two_shot", seed, demonstrations=True)

        run(net, tok, out, seed)
        mark(
            "diagnose",
            None,
            "diagnostics.csv",
            "Exploratory cue order, answer format and history checks",
        )
        return
    if args.stage in ("pilot", "behavior"):
        passed = pilot.behavior(net, tok, rows, cfg, out)
        mark(
            "behavior",
            passed,
            "summary.csv",
            "Explicit observer & physical >=80%, observer pairs >=75% in all languages",
        )
        if args.stage == "behavior":
            return
    if args.stage in ("pilot", "reproduce-causaltom"):
        from .reference import run

        if not (out / "reference_summary.json").exists():
            run(net, tok, out, seed)
        mark(
            "reference",
            None,
            "reference_summary.json",
            "Adaptation, inspect site conditions separately",
        )
    if args.stage in ("pilot", "localize", "fit-das"):
        from .smoke import run

        run(net, tok, rows, out, seed, args.stage != "localize")
        mark(
            "localize",
            None,
            "localize.json",
            "Exploratory English full-residual control",
        )
        if args.stage != "localize":
            mark(
                "fit-das",
                None,
                "smoke.json",
                "Engineering smoke only, no site selection or transfer",
            )


if __name__ == "__main__":
    main()
