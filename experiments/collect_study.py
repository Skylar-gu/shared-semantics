"""Archive compact tables and a disconnect-safe report from complete shards."""

import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path("runs")
OUT = Path("reports/evidence/iteration")


def collect():
    OUT.mkdir(exist_ok=True, parents=True)
    links = []
    text = [
        "# Development queue results",
        "",
        "These are exploratory measurements. No locked or OOD predictions were requested. The language drafts still require independent review.",
        "",
    ]
    for folder, files in {
        "calibration": ["status.json"],
        "behavior-followup": ["kiswahili.csv", "diagnosis.csv", "oracle-summary.json"],
        "transport-dev": ["status.json", "geometry.json"],
        "mechanism": [
            "relational-behavior.csv",
            "relational-metrics.parquet",
            "factorial/summary.json",
        ],
        "target-kiswahili": ["target.csv", "repair-summary.json"],
        "nemo": ["independent.csv", "kiswahili.csv"],
        "apertus-15t": ["behavior.csv"],
    }.items():
        for name in files:
            path = ROOT / folder / name
            if not path.exists():
                links.append(f"- Pending or unavailable `{path}`")
                continue
            dest = OUT / (folder + "-" + name.replace("/", "-"))
            shutil.copyfile(path, dest)
            links.append(f"- [{folder} · {name}](evidence/iteration/{dest.name})")
            if name.endswith(".csv") and name != "relational-behavior.csv":
                frame = pd.read_csv(path)
                text.extend(
                    [
                        f"## {folder} · {path.stem}",
                        "",
                        "| Language | Condition | Question | Correct | Both in pair | Mean outside mass |",
                        "|---|---|---|---:|---:|---:|",
                    ]
                )
                for r in frame.itertuples():
                    text.append(
                        f"| {r.language} | {r.condition} | {r.query} | {r.correct}/{r.n} | {r.both}/{r.pairs} | {r.mean_outside:.2%} |"
                    )
                text.append("")
            if name == "factorial/summary.json":
                text.extend(
                    [
                        "## Destination and access",
                        "",
                        "The destination edit uses a same-world counterfactual prefix. All four means the model answered correctly under zero, visibility, destination and joint edits.",
                        "",
                        "| Language | Observer all four | All queries all four | Joint selective |",
                        "|---|---:|---:|---:|",
                    ]
                )
                for lang, g in json.loads(path.read_text()).items():
                    text.append(
                        f"| {lang} | {g['interaction']['observer']['all_four_correct']}/{g['edits']} | {g['all_four_all_queries']}/{g['edits']} | {g['joint_selective']}/{g['edits']} |"
                    )
                text.append("")
    file = OUT / "transport_summary.csv"
    if file.exists():
        frame = pd.read_csv(file)
        text.extend(
            [
                "## Matched intervention results",
                "",
                "[All arms, shams and intervals](evidence/iteration/transport_summary.csv). The gap is within minus cross on jointly eligible edits. Both same-language ceilings must pass. Even a small gap on this reused panel cannot establish equivalence.",
                "",
                "| Direction | Method | Both ceilings pass | Within | Cross | Gap | Upper 95% | Unrelated stable |",
                "|---|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for r in frame.itertuples():
            if r.source != r.target and r.method in ("native", "mapped"):
                text.append(
                    f"| {r.source} → {r.target} | {r.method} | {r.target_gate and r.source_gate} | {r.matched_within}/{r.matched_n} | {r.matched_cross}/{r.matched_n} | {r.matched_gap:.1%} | {r.matched_upper95:.1%} | {r.stable_unrelated}/112 |"
                )
        text.append("")
    text.extend(["## Evidence", "", *links, ""])
    (OUT.parent.parent / "queue-results.md").write_text("\n".join(text))


if __name__ == "__main__":
    collect()
