"""Common local runner for independent follow-up measurements."""

import json
import os
from pathlib import Path

import pandas as pd
import yaml
from calibration import options, start

from shared_computation import generate, model
from shared_computation.cache import save
from shared_computation.cli import digest
from shared_computation.language_screen import behavior


def gate(frame):
    result = {}
    for (lang, template), g in frame.groupby(["language", "condition"]):
        g = g.set_index("query")
        if "observer" in g.index:
            if g.loc["observer", "pairs"] != 96:
                raise ValueError("Unexpected pilot size")
            result[lang + "-" + template] = bool(
                g.loc["observer", "both"] >= 72
                and min(g.loc["observer", "correct"], g.loc["physical", "correct"])
                >= 154
            )
    return result


def main():
    parser = options()
    parser.add_argument("task", choices=["behavior", "replication", "relational"])
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    paths = [Path(__file__), Path(__file__).with_name("calibration.py")]
    panels = {}
    if args.task == "relational":
        import relational

        paths.append(Path(relational.__file__))
        rows = list(relational.panels(30))
        hashes = {"relational": digest(rows)}
    else:
        import kiswahili

        paths.append(Path(kiswahili.__file__))
        if args.task == "replication":
            cfg["model"] = "mistralai/Mistral-Nemo-Instruct-2407"
            cfg["revision"] = "04d8a90549d23fc6bd7f642064003592df51e9b3"
            os.environ["QWEN_PATH"] = str(Path("data/models/nemo").resolve())
            panels["independent"] = [
                r
                for r in generate.pilot(30)
                if r["query"] in ("observer", "physical", "mover", "unrelated")
            ]
        panels["kiswahili"] = list(kiswahili.panels(30))
        if args.task == "behavior":
            import oracle_diagnosis

            paths.append(Path(oracle_diagnosis.__file__))
            panels["diagnosis"] = list(oracle_diagnosis.panels(30))
        hashes = {k: digest(x) for k, x in panels.items()}
    status = start(args, cfg, paths, hashes)
    if (args.out / "status.json").exists():
        status = json.loads((args.out / "status.json").read_text())
    if args.task == "replication":
        from transformers import AutoTokenizer

        snapshot = json.loads(Path("data/models/nemo/snapshot.json").read_text())
        if snapshot["revision"] != cfg["revision"] or snapshot["repo"] != cfg["model"]:
            raise ValueError("Invalid replication checkpoint")
        tok = AutoTokenizer.from_pretrained(
            **model.source(cfg), padding_side="left", fix_mistral_regex=True
        )
    else:
        tok = model.tokenizer(cfg)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    net = model.load(cfg)
    if args.task == "relational":
        status["results"]["relational"] = relational.run(net, tok, args.out, seed=30)
        save(args.out / "status.json", status)
        return
    for name, panel in panels.items():
        if name not in status["results"]:
            outcome = behavior(net, tok, panel, name, args.out)
            status["results"][name] = outcome
            outcome["behavior_gate"] = gate(pd.read_csv(args.out / outcome["path"]))
            if name == "diagnosis":
                records = [
                    r
                    for p in (args.out / name).glob("*.json")
                    for r in json.loads(p.read_text())
                ]
                save(
                    args.out / "oracle-summary.json",
                    oracle_diagnosis.summarize(records),
                )
            save(args.out / "status.json", status)


if __name__ == "__main__":
    main()
