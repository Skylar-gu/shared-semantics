import json

import pandas as pd
import pytest
import torch
from threadpoolctl import threadpool_limits

from shared_computation.generate import worlds
from shared_computation.probes import LANGUAGES, evaluate, load_pilot


def test_pilot_probes(tmp_path):
    manifest = worlds(30)
    (tmp_path / "worlds.json").write_text(json.dumps(manifest))
    records = []
    for w in manifest:
        for lang in LANGUAGES:
            for template in ("explicit", "paraphrase"):
                for visible in (False, True):
                    records.append(
                        {
                            "language": lang,
                            "template": template,
                            "render_id": f"id-{len(records)}",
                            "world_id": w["world_id"],
                            "query": "observer",
                            "visible": visible,
                            "text": "yes" if visible else "no",
                            "tokens": 10,
                            "positions": '{"final": 9}',
                        }
                    )
    pd.DataFrame(records).to_csv(tmp_path / "behavior.csv", index=False)
    features = torch.zeros(len(records), 1, 1, 24, dtype=torch.bfloat16)
    features[::2, :, :, 0] = 1
    features[1::2, :, :, 1] = 1
    (tmp_path / "features").mkdir()
    torch.save(
        {
            "features": features,
            "ids": [r["render_id"] for r in records],
            "sites": ["final"],
            "layers": [7],
        },
        tmp_path / "features" / "0.pt",
    )
    with threadpool_limits(limits=1):
        table, hidden, layers, sites = load_pilot(tmp_path)
        metrics = evaluate(table, hidden, layers, sites)
    visibility = metrics[metrics.label == "visible"]
    model = visibility[visibility.method == "activation"]
    assert len(model) == 18 and model.both_correct.eq(1).all()
    assert model.n_fit.eq(128).all() and model.n_worlds.eq(32).all()
    assert (
        visibility[visibility.method == "length_position"]
        .balanced_accuracy.eq(0.5)
        .all()
    )
    assert metrics[metrics.method == "recency"].both_correct.eq(0).all()
    manifest[0]["split"] = "test"
    (tmp_path / "worlds.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        load_pilot(tmp_path)
