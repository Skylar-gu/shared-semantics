from shared_computation import fresh_mandarin as fresh
from shared_computation import holdout


def test_new_mandarin_text_preserves_answers_and_spans():
    p = fresh.panels()
    assert len({r["text"] for _, _, rows in p.values() for r in rows}) == 960
    assert len(set(fresh.NAMES) & set(holdout.NAMES["zh"])) == 0
    assert len(set(fresh.ITEMS) & set(holdout.ITEMS["zh"])) == 0
    for worlds, links, rows in p.values():
        by_id = {w["world_id"]: w for w in worlds}
        assert len(worlds) == len(links) == 96
        for r in rows:
            w = by_id[r["world_id"]]
            v = r["visible"]
            e = w["variants"][str(int(v))]["events"][0]
            m, o = e["mover"], e["object"]
            text = r["text"]
            query = r["query"]

            def field(k, row=r, t=text):
                return t[slice(*row["spans"][k])]

            assert field("observer") == fresh.NAMES[w["agents"][1 - m]]
            assert field("mover") == fresh.NAMES[w["agents"][m]]
            assert (
                field("item")
                == fresh.ITEMS[w["objects"][1 - o if query == "unrelated" else o]]
            )
            assert field("object") == fresh.ITEMS[w["objects"][o]]
            assert field("visibility") == holdout.CUES["zh"][int(v)]
            loc = (
                w["initial"][1 - o]
                if query == "unrelated"
                else (
                    w["initial"][o]
                    if query == "observer" and not v
                    else e["destination"]
                )
            )
            assert r["code_to_index"][r["gold"]] == loc
            assert links[w["world_id"]].endswith(w["world_id"][-3:])
