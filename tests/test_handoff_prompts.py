from shared_computation.handoff_prompts import COLORS, EXAMPLES, demonstration, prompt


def test_nested_handoff_examples():
    for lang in COLORS:
        for role in ("observer", "W"):
            row = {"l": lang, "role": role, "p": "instruction\n\nstory\n\nquestion"}
            assert prompt(row, 0, 0) == row["p"]
            for i, (_, _, first, last, _, seen) in enumerate(EXAMPLES):
                gold = last if role == "W" or seen else first
                assert (
                    demonstration(lang, role, i)
                    .removesuffix("色")
                    .endswith(COLORS[lang][gold])
                )
            assert prompt(row, 4, 1).startswith(prompt(row, 2, 0).split("\n\nstory")[0])
            assert prompt(row, 4, 1) == prompt(row, 4, 0) + "\n\nquestion"
