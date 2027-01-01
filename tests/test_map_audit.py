"""The geometry audit must distinguish a shared binary sign from richer signals."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def audit():
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(Path("experiments").resolve()))
        import map_audit

        return map_audit


def test_recover_richer_map_out_of_fold(audit):
    rng = np.random.default_rng(128)
    x = rng.normal(size=(128, 4))
    q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    y = x @ q + 10
    np.testing.assert_allclose(audit.fit(x, y), q, atol=1e-10)
    cv = audit.held_out(x, y)
    assert cv["map_rmse"] < 1e-10
    assert cv["signed_mean_rmse"] > 0.1
    assert cv["translated_map_residual_r2"] == pytest.approx(1.0)


def test_one_sign_survives_world_permutation(audit):
    rng = np.random.default_rng(3)
    x = rng.normal(scale=0.001, size=(128, 4))
    y = rng.normal(scale=0.001, size=(128, 4))
    x[1::2, 0] += 10
    y[1::2, 1] -= 10
    assert audit.dominance(x)["mean_contrast_energy"] > 0.999
    null = audit.nulls(x, y, rng, 500)
    assert null["worlds"]["ge_099"] == 500
    assert null["rows"]["non_ties"] == null["rows"]["sign_agrees"] > 250
    assert null["rows"]["ge_095"] > 120
    assert null["rows"]["le_minus095"] > 120
    assert null["haar"]["ge_095"] < 25


def test_fit_id_guard(audit):
    ids = [
        w["world_id"]
        for w in audit.build_split(30, "fit")
        if len(w["variants"]["0"]["events"]) == 1
    ]
    expected = [w for w in ids[64:128] for _ in range(2)]
    audit.validate_ids(expected)
    for wrong in [ids[0], "dev-31-1-0000", "test-30-1-0000", ids[65]]:
        with pytest.raises(ValueError, match="map-fit IDs"):
            audit.validate_ids([wrong, *expected[1:]])
