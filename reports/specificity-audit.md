# Why did the stationary-object answers change?

**47 of 53 changed predictions matched the clean model's answer when only the visibility wording was flipped.** The clause intervention often reproduces an existing model error or repairs one. The simulator still requires the same answer either way. This post hoc analysis leaves the original unconditional preservation rates in place.

## Independent comparison

Run `uv run --frozen python scripts/audit_specificity.py runs/within`. The script reads only development worlds, prompts and four arms of saved monolingual predictions. It checks query roles, answer mappings, row counts, shared clean predictions and identity-patch parity. The 56 development worlds give 112 directions per language. Both directions, translations and reciprocal donor pairs are dependent. Treat counts as descriptive.

| Stationary object's location according to the observer | EN | FR | ZH |
|---|---:|---:|---:|
| Clean correct /112 | 95 | 89 | 92 |
| Answer changes under a text visibility flip /112 | 18 | 18 | 28 |
| Answer changes under a clause patch /112 | 12 | 15 | 26 |
| Of those changes, matches text flip | 10/12 | 14/15 | 23/26 |
| Right to wrong / wrong to right | 4 / 8 | 8 / 7 | 14 / 12 |
| Changes when both objects end together /58 | 12 | 15 | 18 |
| Changes when objects end apart /54 | 0 | 0 | 8 |
| Changes if both clean versions correct | 1/86 | 1/80 | 2/78 |
| Equal-norm random changes on same subset | 0/86 | 1/80 | 2/78 |
| Reversed contrast changes on same subset | 1/86 | 2/80 | 1/78 |

For the last three rows, require correct recipient predictions on both natural versions of this control question, without filtering on donor accuracy. This selects easier cases. Four regressions remain, in English 0165, French 0102 and Mandarin 0198 and 0160 (world prefix `dev-30-1-`). Small counts preclude an equivalence claim.

## What the controls distinguish

* Of 26 new errors, 22 point to the moved object's **starting** location. Only 10 match the target answer for the patched observer question about the moved object. Those counts overlap. A simple tendency to emit the requested target code cannot explain most regressions. All eight French regressions occurred when adding visibility and both objects ended together. Seven chose the moved object's starting location.
* On 29 of 56 worlds the destination already contains the stationary object. Adding visibility then gives the same correct code for both objects, hiding possible wrong-object retrieval. Preserve this condition and also score trials where the correct answers differ. In the latter group, the model can reveal a mix-up.
* Physical and mover answers never changed, but both ask about the moved object and always have the destination as gold. The stationary-object question always asks about the observer. The missing mover × stationary-object question prevents separating sensitivity to the observer from sensitivity to an object that never moved.
* Mandarin changes were 20/56 for mover index 0 and 6/56 for index 1. This index selects a different set of observer names. The two groups also have 34 versus 24 shared-destination prompts. The mover index differs from randomized mention order. English changes include 9/40 when the stationary answer appears first versus 3/72 elsewhere. French and Mandarin show no similar enrichment. These are exploratory associations with many correlated features.

For the next fit/development design, cross both agents with both objects, rotate answer order within each history and balance shared destinations independently of mover and name. Include trials where both objects move with opposite visibility. Compare each patch to the matched textual edit and to the simulator, reporting both uncontrolled and clean-pair subsets. This separates fidelity to the model's own computation from fidelity to the intended causal rule.
