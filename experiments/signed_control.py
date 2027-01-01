"""Can an instructed binary sign reproduce the mapped response without a donor?"""

import json
from pathlib import Path

import torch
import yaml
from calibration import (
    evaluate,
    fingerprint,
    load_basis,
    options,
    replay_challenge,
    start,
)
from transport import (
    coordinates,
    expand,
    load_gate,
    mapping_panel,
    projection,
    verify_sites,
)

from shared_computation import model
from shared_computation.cache import save
from shared_computation.cli import digest
from shared_computation.pilot import clock, profile
from shared_computation.selective import QUERIES, Assay


def fit_stats(x):
    if x.shape != (128, 4):
        raise ValueError("Expected 64 interleaved fit pairs")
    difference = x[1::2] - x[::2]
    mean = difference.mean(dim=0)
    if not torch.isfinite(difference).all() or mean.norm() <= 0:
        raise ValueError("Invalid contrast")
    return mean, difference.norm(dim=1).mean()


def fixed_shift(keys, target_mean, mode, length=None):
    if mode in ("fixed", "inverted"):
        if length is not None:
            raise ValueError("Fixed control cannot use source lengths")
        vector = target_mean if mode == "fixed" else -target_mean
    elif mode in ("mean_length", "donor_length"):
        expected = () if mode == "mean_length" else (len(keys),)
        if length is None or length.shape != expected or not (length >= 0).all():
            raise ValueError("Invalid source norm")
        vector = length[..., None] * (target_mean / target_mean.norm())
    else:
        raise ValueError("Unknown control")
    signs = target_mean.new_tensor([-1 if v else 1 for _, v, _ in keys])
    return signs[:, None] * vector


@torch.no_grad()
def main():
    parser = options()
    parser.add_argument("--prior", type=Path, default=Path("runs/transport-dev"))
    parser.add_argument("--calibration", type=Path, default=Path("runs/calibration"))
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    scales = load_gate(args.calibration, args.bases)
    prior = json.loads((args.prior / "manifest.json").read_text())
    old = json.loads((args.prior / "status.json").read_text())
    dev = replay_challenge(args.calibration)
    panel = mapping_panel(scales)
    if (
        digest(prior) != old["manifest"]
        or digest(panel) != prior["inputs"]["map"]
        or digest(dev) != prior["inputs"]["dev"]
        or scales != prior["inputs"]["scales"]
        or not all(old["within"][lang + "-mapped"] for lang in scales)
    ):
        raise ValueError("Unverified development input")
    path = args.prior / "maps.pt"
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["ids"] != [w for w in panel[1] for _ in range(2)]:
        raise ValueError("Alignment subset changed")
    files = [
        Path(__file__).with_name(k)
        for k in ("calibration.py", "transport.py", "signed_control.py")
    ]
    status = start(
        args,
        cfg,
        files,
        {"alignment": fingerprint(path), "prior": digest(prior), "scales": scales},
    )
    tok = model.tokenizer(cfg)
    net = model.load(cfg)
    torch.cuda.reset_peak_memory_stats()
    begin = clock()
    charts = {
        l: projection(load_basis(args.bases, l, cfg).to(net.device), l) for l in scales
    }
    stats = {l: fit_stats(data["coordinates"][l].to(net.device)) for l in scales}
    tasks = {l: Assay(net, tok, dev, l, QUERIES) for l in scales}
    for l, t in tasks.items():
        verify_sites(t, tok, l)
    folder = args.out / "predictions"
    tokens = 0
    for target, task in tasks.items():
        arms = [(target, "fixed"), (target, "inverted")]
        arms += [
            (s, m)
            for s in scales
            if s != target
            for m in ("mean_length", "donor_length")
        ]
        volume = sum(r["tokens"] for r in task.data.values())
        tokens += volume * (1 + len(arms))
        for source, mode in arms:

            def shift(keys, i, source=source, target=target, mode=mode):
                length = None
                if mode == "mean_length":
                    length = stats[source][1]
                if mode == "donor_length":
                    z = coordinates(tasks[source].delta(keys), charts[source])
                    length = z.norm(dim=1)
                z = fixed_shift(keys, stats[target][0], mode, length)
                return scales[target] * expand(z, charts[target])

            name = f"{source}-{target}-{mode}"
            summary = evaluate(task, target, folder, name, shift, donor=tasks[source])
            status["results"][name] = summary
            print(name, summary, flush=True)
            save(args.out / "status.json", status)
    status["profile"] = profile(begin, tokens)
    status["reason"] = (
        "Signed ablation on development only. Fixed and inverted arms have no donor. Use the paired mapped mask in the analysis."
    )
    save(args.out / "status.json", status)


if __name__ == "__main__":
    main()
