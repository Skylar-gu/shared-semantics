"""Recompute the two-witness English selective outcome from saved color logits."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def read(folder, arm):
    x = pd.read_parquet(folder / f"{arm}.parquet")
    assert len(x) == 3072 and x.world_id.nunique() == 96 and x.donor_ok.all()
    scores = np.stack(x.logits)
    assert set(x.gold.str.strip()) == {"red", "white"}
    margin = (scores[:, 0] - scores[:, 1]) * np.where(
        x.gold.str.strip() == "red", 1, -1
    )
    np.testing.assert_array_equal(margin, x.margin)
    np.testing.assert_array_equal(
        np.where(scores[:, 0] >= scores[:, 1], "red", "white"), x.pred.str.strip()
    )
    return x.set_index(["story_id", "query"]).sort_index()


def recount(folder):
    base = read(folder, "clean")
    summary = pd.read_csv(folder / "summary.csv").set_index("arm")
    assert len(summary) == 5
    info = base.xs("target", level="query")
    assert (
        info.groupby(["world_id", "order", "other_seen"]).visible.nunique().eq(2).all()
    )
    assert info.groupby(["world_id", "order", "other_seen"]).gold.nunique().eq(2).all()
    eligible = info.margin > 0
    controls = ["other", "physical", "mover"]
    all_good = (base.margin.unstack() > 0).all(axis=1)
    data = []
    for arm in summary.index:
        x = read(folder, arm)
        assert base.index.equals(x.index) and base.gold.equals(x.gold)
        stable = (x.pred == base.pred).unstack()
        win = eligible & x.margin.unstack().target.lt(0)
        joint = win & stable[controls].all(axis=1)
        strict = win & all_good & x.margin.unstack()[controls].gt(0).all(axis=1)
        assert (eligible.sum(), win.sum(), joint.sum(), stable.other.sum()) == tuple(
            summary.loc[arm, ["eligible", "wins", "joint", "other_stable"]]
        )
        for name, mask in [
            ("all", eligible),
            ("first", ~info["last"]),
            ("last", info["last"]),
            ("A", info.focus == "A"),
            ("B", info.focus == "B"),
        ]:
            if name == "all":
                mask = info.donor_ok
            data.append(
                {
                    "arm": arm,
                    "target": name,
                    "n": mask.sum(),
                    "eligible": (mask & eligible).sum(),
                    "wins": (mask & win).sum(),
                    "other_stable": (mask & stable.other).sum(),
                    "joint": (mask & joint).sum(),
                    "all_clean": (mask & all_good).sum(),
                    "strict_joint": (mask & strict).sum(),
                }
            )
    return pd.DataFrame(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = recount(args.folder)
    result.to_csv(args.out, index=False)
    print(result.query("target=='all' or arm=='swap'").to_string(index=False))
