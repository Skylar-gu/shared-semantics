"""Summarize monolingual interventions using reciprocal-pair bootstrap draws."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shared_computation.selectivity_report import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    output = args.run / "selectivity.json"
    report = {
        "draws": 5000,
        "seed": 30,
        "unit": "reciprocal donor pair",
        "interval": "percentile, two-sided 95%, omitting empty bootstrap denominators",
        "directions": "conditioned on correct recipient and both donor observer predictions",
        "languages": {
            lang: summarize(args.run / lang / "eval") for lang in ("en", "fr", "zh")
        },
    }
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if output.exists() and output.read_text() != text:
        raise FileExistsError(output)
    if not output.exists():
        temp = output.with_suffix(".tmp")
        temp.write_text(text)
        temp.replace(output)
    print(output)


if __name__ == "__main__":
    main()
