"""New worked handoffs for the archived single-object color task."""

COLORS = {
    "en": ["red", "blue", "green", "yellow", "black", "white"],
    "fr": ["rouge", "bleue", "verte", "jaune", "noire", "blanche"],
    "zh": list("红蓝绿黄黑白"),
}
CAST = {
    "en": [
        ("Mia", "Leo", "pen"),
        ("Sam", "Nora", "ball"),
        ("Iris", "Hugo", "cup"),
        ("Max", "Lina", "hat"),
    ],
    "fr": [
        ("Mia", "Léo", "le stylo"),
        ("Sam", "Nora", "la balle"),
        ("Iris", "Hugo", "la tasse"),
        ("Max", "Lina", "le chapeau"),
    ],
    "zh": [
        ("小芳", "小林", "钢笔"),
        ("小强", "小梅", "皮球"),
        ("小雨", "小杰", "杯子"),
        ("小海", "小兰", "帽子"),
    ],
}
# Box list, initial, first destination, second destination, seen flags.
EXAMPLES = [
    ((0, 1, 2), 1, 2, 0, True, True),
    ((3, 5, 4), 4, 3, 4, False, False),
    ((5, 2, 3), 2, 5, 2, False, True),
    ((4, 0, 1), 0, 1, 4, True, False),
]


def demonstration(lang, role, index):
    boxes, initial, first, last, saw_first, saw_last = EXAMPLES[index]
    a, b, obj = CAST[lang][index]
    x, y, z, start, d1, d2 = [COLORS[lang][i] for i in (*boxes, initial, first, last)]
    physical = role == "W"
    answer = d2 if physical or saw_last else d1
    if lang == "en":
        v1, v2 = ["sees" if v else "does not see" for v in (saw_first, saw_last)]
        story = (
            f"Story: There are three boxes in a room: a {x} box, a {y} box and a {z} box. "
            f"The {obj} is in the {start} box. {a} and {b} both see it there. "
            f"{a} moves the {obj} to the {d1} box. {b} {v1} this move. "
            f"{b} moves the {obj} to the {d2} box. {a} {v2} this move."
        )
        q = (
            f"Where is the {obj} really?"
            if physical
            else f"Where does {a} think the {obj} is?"
        )
        return f"{story}\n\nQuestion: {q}\nAnswer: {answer}"
    if lang == "fr":
        v1, v2 = ["voit" if v else "ne voit pas" for v in (saw_first, saw_last)]
        story = (
            f"Histoire : Il y a trois boîtes dans une pièce : une boîte {x}, une boîte {y} et une boîte {z}. "
            f"{obj.capitalize()} est dans la boîte {start}. {a} et {b} l'y voient. "
            f"{a} déplace {obj} dans la boîte {d1}. {b} {v1} ce déplacement. "
            f"{b} déplace {obj} dans la boîte {d2}. {a} {v2} ce déplacement."
        )
        q = f"Où est réellement {obj} ?" if physical else f"Selon {a}, où est {obj} ?"
        return f"{story}\n\nQuestion : {q}\nRéponse : {answer}"
    v1, v2 = ["看到了" if v else "没有看到" for v in (saw_first, saw_last)]
    story = (
        f"故事：房间里有三个盒子：{x}色盒子、{y}色盒子和{z}色盒子。"
        f"{obj}在{start}色盒子里。{a}和{b}都看到了。"
        f"{a}把{obj}移到了{d1}色盒子里。{b}{v1}这次移动。"
        f"{b}把{obj}移到了{d2}色盒子里。{a}{v2}这次移动。"
    )
    q = f"{obj}实际上在哪个盒子里？" if physical else f"{a}认为{obj}在哪个盒子里？"
    return f"{story}\n\n问题：{q}\n回答：{answer}色"


def prompt(row, shots, repeat):
    instruction, story, question = row["p"].split("\n\n")
    demos = [demonstration(row["l"], row["role"], i) for i in range(shots)]
    return "\n\n".join([instruction, *demos, story, question] + [question] * repeat)


def records(folder):
    import json
    from itertools import product

    histories = {
        r["i"]: r["mv"]
        for r in json.loads((folder / "pilot2.json").read_text())
        if r["k"] == 2 and r["vis"]
    }
    for r in json.loads((folder / "pilot.json").read_text()):
        if r["k"] != 2 or r["role"] not in ("observer", "W"):
            continue
        i, lang, role, vis = (r[key] for key in ("i", "l", "role", "vis"))
        m1, m2 = histories[i]
        for shots, repeat in product((0, 2, 4), (0, 1)):
            yield {
                "render_id": f"{lang}-{i}-{role}-{vis}-{shots}-{repeat}",
                "lang": lang,
                "world_id": i,
                "role": role,
                "visible": vis,
                "shots": shots,
                "repeat": repeat,
                "handoff": m1[0] != m2[0],
                "boxes": r["boxes"],
                "gold": r["gold"],
                "archived": r["pred"],
                "text": prompt(r, shots, repeat),
            }
