"""One local model load for the factorial control and frozen probe extraction."""

from pathlib import Path

import factorial
import relational
import yaml
from calibration import fingerprint, options, start

from shared_computation import model
from shared_computation.cache import save
from shared_computation.cli import digest


def main():
    args = options().parse_args()
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    status = start(
        args,
        cfg,
        [
            Path(__file__),
            Path(factorial.__file__),
            Path(relational.__file__),
            Path(__file__).with_name("calibration.py"),
        ],
        {
            "relational": digest(relational.panels(30)),
            "calibration": fingerprint(Path("runs/calibration/status.json")),
        },
    )
    tok = model.tokenizer(cfg)
    net = model.load(cfg)
    status["results"]["relational"] = relational.run(net, tok, args.out)
    save(args.out / "status.json", status)
    status["results"]["factorial"] = factorial.run(net, tok, args.out)
    status["reason"] = (
        "Development-only matched probes and within-language joint positive control"
    )
    save(args.out / "status.json", status)


if __name__ == "__main__":
    main()
