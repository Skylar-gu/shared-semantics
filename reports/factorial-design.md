# Does a destination edit depend on seeing the move?

Exploratory one-move development study · 30 December 2026

A person who missed the move should retain the starting location when only the destination changes. If the visibility edit makes the same person see the move, changing the destination should change their answer. The physical and mover questions should change in either visibility state. Beliefs about the other object should stay fixed.

## Scope and sample

[The study](../experiments/factorial.py) uses seed 30 and only languages qualifying in both one-move calibration panels. It verifies the calibration manifest, protected rank-one basis and original development panel. Keep the saved per-language scale. Use all 56 original development worlds for clean scoring and donor availability. Select 24 recipients, six per mover × moved object. Twelve original moves end in the other object’s box. The remaining twelve end in the empty box. The new destination is the unique third location distinct from the original destination and the moved object’s starting box.

The two color variants must have equal token counts in every qualifying language. Within that constraint choose the allocation closest to three co-locations in each role combination by minimizing the sum of squared deviations, then sample deterministically within cells. The design balances the margins. Within each role the number of co-locations can vary. A destination change necessarily toggles co-location. The same 24 recipients appear in every language and no model outcomes enter their selection. The underlying development histories were already used for scale selection.

## Five conditions at decoder output 20

- **Zero** adds zero at the same sites. Stop if its prediction differs from unpatched inference.
- **Visibility (V)** uses the pre-existing matched different-world same-language donor. Project the intended visibility difference onto the frozen direction per position from the last visibility subtoken through event punctuation. Apply the saved scale.
- **Destination (D)** uses a full-rank residual difference from the same world with its destination changed and original visibility retained. Include the first changed token through event punctuation. Verify the only token differences fall between the end of the object and the end of the destination. Shorter edits receive leading zeros.
- **Joint** adds V and D, including their overlap. The donor visibility shift stays fixed when adding D. No refit or joint target activation is used.
- **Random** replaces the joint shift with a Gaussian direction matched in norm at each position. This sham matches joint magnitude only.

Each shift comes from an observer prompt prefix and is reused across all four recipient questions. No question or option tokens are patched. The destination arm is a **same-world positive control** for whether changing the residual prefix can reproduce the corresponding textual edit. This broad shift can carry color words and downstream consequences together. It cannot establish an isolated destination representation, transfer between donors or a shared algorithm across languages. It leaves keys and values computed before the patched output unchanged.

## Count the full response pattern

The four deterministic references are independently read from simulator replay under the two destinations crossed with the two visibility states. The three letters map to starting location S, original destination A and alternate destination B in a world-specific order. U denotes the original position of the unrelated object.

| Query | Zero | V | D | Joint |
|---|---|---|---|---|
| Observer originally missed | S | A | S | B |
| Observer originally saw | A | S | B | S |
| Physical and mover | A | A | B | B |
| Unrelated | U | U | U | U |

Each language contributes 24 paired worlds and 48 directional edits. Relative to zero, V has 48 changed observer prompts and 144 unchanged controls. D has 24 changed observer prompts, 48 changed physical and 48 changed mover prompts, plus 72 unchanged controls. Joint has 144 changed prompts and 48 unchanged controls. All counts retain natural model errors. The two directions are repeated measurements of each history, and some recipients serve as each other’s donors. Avoid independent-prompt uncertainty estimates.

For each query and initial visibility, report exact counterfactual hits, the same reference scored against zero and random answers, agreement of unpatched textual edits with the oracle, flips and preservation. Secondary eligible counts require a correct clean base prediction. V and joint additionally require both clean visibility donor answers correct. D and joint additionally require a correct natural destination-only prediction on the queried recipient. This conditions on some outcomes of interest. Eligible groups can differ between arms. Prefer the full denominators for comparisons.

The interaction compares D against zero and joint against V on the same recipient. Assign each comparison to the **effective** visibility after any V edit. Report destination-induced flips separately on seen and missed branches. An observer should flip only on the seen branch. Require exact answers across all four cells to rule out flips to the third box. Compare the same criterion on actual textual variants. `joint_selective` counts joint edits with all three changed answers correct and the unrelated prediction preserved, including any initial unrelated error. `all_four_all_queries` requires all sixteen answers correct for one directional edit.

## Execution

Call `run(net, tok, out, seed=30)` from the frozen Qwen runner. The function checks calibration and writes a resumable manifest, paired input prompts, batches of predictions and `summary.json` under `out/factorial/`. Each batch stores separate natural and simulator predictions by condition, forced-choice logits and probabilities, out-of-code mass, unrestricted top token and patch norms. The reported profile covers clean scoring, capture and interventions after model loading. Recompute the summary with `summarize(rows)` on a single language’s concatenated `batch_*.json` records. Run `uv run --frozen pytest -q tests/test_factorial.py` for synthetic checks of alignment, composition and scoring.
