"""Kiswahili matched text and intermediate repair diagnostics."""

from pathlib import Path

import kiswahili
import kiswahili_target
import pandas as pd
import yaml
from calibration import options, start

from shared_computation import model
from shared_computation.cache import save
from shared_computation.cli import digest
from shared_computation.language_screen import behavior


def main():
    args = options().parse_args()
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    rows = list(kiswahili_target.panels(30))
    paths = [
        Path(__file__),
        Path(kiswahili.__file__),
        Path(kiswahili_target.__file__),
        Path(__file__).with_name("calibration.py"),
    ]
    repair = Path(__file__).with_name("kiswahili_repair.py")
    if repair.exists():
        paths.append(repair)
    status = start(args, cfg, paths, {"rows": digest(rows)})
    tok = model.tokenizer(cfg)
    net = model.load(cfg)
    result = behavior(net, tok, rows, "target", args.out)
    frame = pd.read_csv(args.out / result["path"]).set_index(["condition", "query"])
    result["screens"] = {}
    for (condition, query), g in frame.iterrows():
        if query != "observer":
            continue
        physical = frame.loc[(condition.split("-")[0], "physical")]
        result["screens"][condition] = bool(
            g.both >= 72 and min(g.correct, physical.correct) >= 154
        )
    status["results"]["target"] = result
    save(args.out / "status.json", status)
    if repair.exists():
        import kiswahili_repair

        kiswahili_repair.run(net, tok, args.out, seed=30)
        status["results"]["repair"] = "repair-summary.json"
        save(args.out / "status.json", status)


if __name__ == "__main__":
    main()
