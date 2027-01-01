from itertools import combinations

import pytest

from shared_computation.generate import worlds
from shared_computation.splits import (
    COUNTS,
    build,
    build_split,
    manifest,
    visibility_pairs,
)


def test_partition():
    data = build(30)
    assert {k: len(v) for k, v in data.items()} == COUNTS
    assert manifest(data) == manifest(build(30))
    keys = {}
    for split, records in {**data, "pilot": worlds(30)}.items():
        keys[split] = {(tuple(w["agents"]), tuple(w["objects"])) for w in records}
        histories = set()
        for w in records:
            events = w["variants"]["0"]["events"]
            key = (
                tuple(w["agents"]),
                tuple(w["objects"]),
                tuple(w["locations"][i] for i in w["initial"]),
                events[-1]["mover"],
                events[-1]["object"],
                events[-1]["destination"],
            )
            assert key not in histories
            histories.add(key)
            if len(events) > 1:
                handoff = (
                    events[-1]["mover"] != events[-2]["mover"]
                    and events[-1]["object"] == events[-2]["object"]
                )
                assert handoff == (split == "ood")
    for a, b in combinations(keys.values(), 2):
        assert a.isdisjoint(b)


def test_donors():
    dev = build_split(7, "dev")
    pairs = list(visibility_pairs(dev, "en", "zh"))
    assert len({p["pair_id"] for p in pairs}) == 400
    for p, q in zip(pairs[::2], pairs[1::2], strict=True):
        assert p["clean"] == q["patched"]
        assert p["patched"] == q["clean"]
        assert p["changed"] == q["changed"]
        assert p["recipient_base"] == q["recipient_cf"]
        assert p["from_value"] != q["from_value"]
    with pytest.raises(ValueError):
        list(visibility_pairs([dev[0], build_split(7, "test")[0]], "en", "zh"))
