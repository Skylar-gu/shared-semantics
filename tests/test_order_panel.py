import numpy as np
import pytest

from scripts.order_report import archive, center, comparisons, counts, metrics
from shared_computation import fresh_mandarin, order_panel


def test_reorder_preserves_choices_and_codes():
    for lang in order_panel.LANGS:
        worlds, _, prompts = order_panel.panels(lang)["recipient"]
        assert len(prompts) == 768
        r = prompts[0]
        if lang == "zh":
            assert r == fresh_mandarin.render(worlds[0], "observer", False)
        prefix, options = r["text"].rsplit("\n", 1)
        checksums = set()
        for perm in order_panel.ORDERS:
            other = order_panel.reorder(r, perm)
            assert other["text"] == prefix + "\n" + "   ".join(
                options.split("   ")[i] for i in perm
            )
            assert other["codes"] == r["codes"] and other["gold"] == r["gold"]
            assert other["code_to_index"] == r["code_to_index"]
            checksums.add(other["prompt_checksum"])
        assert len(checksums) == 6
        with pytest.raises(ValueError):
            order_panel.reorder(r, (0, 0, 1))


def test_exact_transition_union_and_ties():
    x = np.array([[[0, 0, 0, 0, 0, 0], [0, 0, 1, 1, 0, 0]]])
    y = np.array([[[1, 2, 1, 2, 0, 0], [1, 1, 1, 2, 0, 2]]])
    t = np.zeros_like(x, dtype=bool)
    t[0, 1, 0] = True
    a = x, y, t
    # Same transition, different end, one change, different start, neither, one change.
    assert counts(a, a, [0], [1], "all").tolist() == [[6, 5, 3, 1]]
    assert counts(a, a, [0], [1], "untied").tolist() == [[5, 4, 2, 0]]
    assert counts(a, a, [0], [1], "matched_start").tolist() == [[4, 3, 2, 1]]


def test_archive_reconstructs_twenty():
    x, y, t = archive()["stationary", "en"]
    assert (x != y).sum((0, 2)).tolist() == [20, 20]
    assert counts((x, y, t), (x, y, t), [0], [1], "all").sum(0).tolist() == [
        192,
        36,
        4,
        3,
    ]


def test_all_orders_perfectly_aligned():
    x = np.zeros((4, 6, 2), dtype=int)
    y = x.copy()
    y[:, :, 0] = 2
    table = comparisons(
        {
            (q, l): (x, y, x.astype(bool))
            for q in ["stationary", "intended"]
            for l in order_panel.LANGS
        },
        "test",
    )
    assert (table.rate == 1).all()
    assert (table.difference == 0).all()
    assert (table[table.comparison == "matched"].union == 4 * 6).all()
    assert (table[table.comparison != "matched"].union == 4 * 30).all()


def test_logit_average_strict_and_mapping():
    gold = np.array([[[[0, 2, 1, 1], [1, 2, 1, 1]]]])
    clean = np.eye(3)[gold].repeat(6, 1)
    edit = clean[:, :, ::-1].copy()
    edit[0, 0, 0, 0] = [1, 1, 0]
    edit[0, 1, 1, 1] = [1, 0, 0]
    data = {
        "gold": gold,
        "clean": clean,
        "local": edit,
        "mapping": np.broadcast_to([2, 0, 1], (1, 1, 2, 4, 3)),
    }
    scores = metrics(data, "local")
    assert scores["counter"].sum() == 11 and scores["joint"].sum() == 10
    assert scores["tied"].sum() == 1
    assert scores["edited"][0, 1, 1, 1] == 2
    assert metrics(data, "local", True)["joint"].all()


def test_center_preserves_direction_and_option_strata():
    x = np.arange(4 * 6 * 2, dtype=float).reshape(4, 6, 2)
    result = center(x, np.array([False, True, True, False]))
    assert np.all(result[0] == -18) and np.all(result[1] == -6)


def test_swap_lines_retains_references():
    from shared_computation.question_order import question_last

    for lang in order_panel.LANGS:
        rows = order_panel.panels(lang)["recipient"][2]
        for r in rows[:8]:
            src = order_panel.reorder(r, (2, 0, 1))
            dst = question_last(src)
            stem, question, options = src["text"].rsplit("\n", 2)
            assert dst["text"] == f"{stem}\n{options}\n{question}"
            for field, (a, b) in r["spans"].items():
                i, j = dst["spans"][field]
                assert r["text"][a:b] == dst["text"][i:j]
            with pytest.raises(ValueError):
                question_last(dst)


def test_layout_permutations_hold_both_directions_together():
    import pandas as pd

    from scripts.order_residuals import holm, residuals

    layout, order, visible = np.indices((96, 6, 2)).reshape(3, -1)
    frame = pd.DataFrame(
        {
            "layout": layout,
            "order": order,
            "visible": visible,
            "shared": layout % 2 == 0,
            "changed": layout % 3 == visible,
            "delta": layout % 3 + visible,
        }
    )
    data = pd.concat([frame.assign(language=l) for l in order_panel.LANGS])
    df = residuals(data)
    np.testing.assert_allclose(df.r, 1)
    assert (df.holm < 0.01).all()
    np.testing.assert_allclose(holm([0.05, 0.001, 0.04]), [0.08, 0.003, 0.08])
    with pytest.raises(ValueError):
        residuals(data.iloc[1:])
