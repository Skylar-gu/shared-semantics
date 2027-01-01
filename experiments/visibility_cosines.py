"""Compare unaligned mean visibility contrasts in Qwen residual coordinates."""
import csv
import json
from itertools import combinations
from pathlib import Path

import torch
from torch.nn.functional import cosine_similarity

langs = ("en", "fr", "zh")


def main():
    rows = []

    def compare(panel, layer, site, means, n):
        for a, b in combinations(means, 2):
            c = cosine_similarity(means[a], means[b], dim=0)
            rows.append((panel, layer, site, n, a, b, float(c)))

    fit = {l: torch.load(f"runs/protected/{l}/basis.pt", weights_only=True,
                         map_location="cpu") for l in langs}
    ids = fit["en"]["worlds"]
    assert all(v["worlds"] == ids and v["layer"] == 20 for v in fit.values())
    for site, i in [("visibility", 0), ("demonstrative", 1), ("move_last", -2),
                    ("event_end", -1)]:
        compare("fit", 20, site, {l: fit[l]["mean"][i].double() for l in langs}, len(ids))

    pilot = Path("runs/pilot")
    worlds = json.loads((pilot / "worlds.json").read_text())
    keys = [w["world_id"] for w in worlds if len(w["variants"]["0"]["events"]) == 1]
    assert len(set(keys)) == len(keys) == 96
    assert all(w["variants"]["0"]["answers"]["observer"] !=
               w["variants"]["1"]["answers"]["observer"] for w in worlds if w["world_id"] in keys)
    raw = {}
    for p in sorted((pilot / "features").glob("*.pt")):
        d = torch.load(p, weights_only=True, map_location="cpu")
        for key, x in zip(d["ids"], d["features"], strict=True):
            assert key not in raw
            raw[key] = x[d["layers"].index(20)].double()
        sites = d["sites"]
    means = {}
    for t in ("explicit", "paraphrase"):
        for l in langs:
            by_visibility = [
                torch.stack([raw[f"{k}-{l}-{l}-{t}-{v}-observer"] for k in keys])
                for v in (0, 1)
            ]
            means[f"{l}-{t}"] = (by_visibility[1] - by_visibility[0]).mean(0)
    for i, site in enumerate(sites):
        compare("pilot", 20, site, {k: x[i] for k, x in means.items()}, len(keys))
    out = Path("runs/visibility-cosines-v1")
    out.mkdir(exist_ok=False)
    with (out / "cosines.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["panel", "block", "site", "pairs_per_mean", "a", "b", "cosine"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
