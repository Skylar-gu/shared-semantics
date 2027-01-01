from pathlib import Path


def test_omitted_direction(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    import torch
    from qwen_gain import omit, select

    basis = {
        key: torch.nn.functional.normalize(
            torch.randn(
                count, 16, generator=torch.Generator().manual_seed(count + seed)
            ),
            dim=1,
        )
        for seed, (key, count) in enumerate([("en", 4), ("fr", 5), ("zh", 4)])
    }
    for lang, original in basis.items():
        a = omit(basis, lang)
        b = omit({**basis, lang: original.flip(1)}, lang)
        assert torch.allclose(a, b)
        assert a.shape == (4, 16)
        assert torch.allclose(a.norm(dim=1), torch.ones(4))
    data = [
        {"candidate": False, "gain": 0.8, "joint": 100},
        {"candidate": True, "gain": 0.9, "joint": 85},
        {"candidate": True, "gain": 0.7, "joint": 85},
    ]
    assert select(data) == 0.7
    assert select(data[:1]) is None
