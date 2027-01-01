# Which move determined the answer?

Development diagnostic · 30 December 2026 · Seed 30

When a person sees the first move of an object and misses the second, the first destination should still determine their answer. If they see only another object move, their answer should stay at the starting box. The earlier [two-event result](selectivity.md) predicts an increase in physical answers when only that unrelated move is seen. This panel separates those predictions using **three different locations for the queried object**.

## Panel

[Generate the prompts and score saved predictions](../experiments/oracle_diagnosis.py) using only the 48 three-move records from the main development split. Reuse names, objects, colors, initial placements, mention order and the original final mover and object. Arrange new histories in which that mover handles both objects. One object moves twice and the other moves once, equally often before, between and after the two target moves. The other object goes to the initially empty box, which is the target’s first destination in half the histories and its second in the rest. The boxes are opaque and observation supplies only the moved item and its new box. Seeing an update to one item provides no direct evidence about the contents of the box.

Each mover × target role gets all six permutations of the three positions along the target’s route under each alphabet (GHI and JKL). Each letter is correct eight times per 48-history cell. Match all eight visibility configurations, all three languages (English, French and Mandarin), and two tasks. In the social task ask for the nonmover’s belief. In the non-social task a screen lists the box for each item and updates the entry only when it registers that item’s move. A human still moves the items. The screen has exactly the same information as the observer. This control changes wording and makes the update rule explicit, so a difference alone cannot establish a social mechanism.

The three bits in `flags` denote visibility of the **early target, distractor, late target**, in that order even when the distractor comes first or last. The 2,304 location prompts are supplemented by 576 questions about physical location on 010 and 011, testing retrieval with an observed distractor and the first target move missed. The physical questions therefore cover a restricted subset of histories. No test or OOD records enter generation. These machine-authored templates still require independent speaker review.

## Predictions and denominators

The three entries in each `choice_counts_by_flags` array are the starting box, first target destination and final target destination. The replay oracle predicts the starting box for 000 and 010, the intermediate box for 100 and 110, and the final box whenever the last bit is one.

| Rule | Prediction | Disagreements with replay per language and task |
|---|---|---:|
| `observed` | Last visible move of the queried object, else its initial position | 0 |
| `recency` | Final physical position of the queried object | 192 |
| `global_visibility` | Final physical position if any move was visible, else the initial position | 144 |
| `last_any` | Destination of the latest visible move of either object, else the queried object’s initial position | 80 |

On 010, replay predicts the initial position, the global cue predicts the final position and the latest visible move predicts the distractor’s destination. Those three predictions differ in 24 histories. On 000 the global cue and physical recency disagree in all 48. The saved summary compares all six pairs of rules **only on their disagreements**, with both counts and the full denominator. The third option can match neither. Contrasts give the left agreement fraction minus the right. Intervals use 5,000 percentile bootstrap draws over base histories, retaining matched flags. These are exploratory intervals across repeated measurements with no multiplicity correction.

Toggle one bit at a time in each history. Per task and language the late target always changes the correct location (192 pairs), while the early target changes it only when the late target is missed (96 changed and 96 masked pairs). The distractor has 192 unchanged pairs. Report both-correct pairs and unchanged predictions separately. The physical controls have 48 unchanged late-toggle pairs. The standard behavior CSV groups by the late bit, so its physical pair count must stay separate from the changed location denominator.

The key distractor comparison is accuracy on 010 minus 000, then 110 minus 100. Negative differences indicate errors induced by seeing an unrelated move. Report losses and repairs separately. The display minus observer contrasts pair each task with the same world and flags. A pattern consistent with a shortcut does not identify an internal computation or qualify causal transport.

## Recompute

Pass `list(panels(30))` to `shared_computation.language_screen.behavior(net, tok, rows, "diagnosis", out)` in a fresh versioned run. Read its numeric JSON shards without loading a model using the following command, replacing RUN_ID with that run’s ID.

```bash
PYTHONPATH=src uv run --frozen python -m experiments.oracle_diagnosis runs/RUN_ID
uv run --frozen pytest -q tests/test_oracle_diagnosis.py
```

The analysis checks regenerated IDs, checksums, mappings, labels and completeness before printing JSON. The tests use artificial predictions with known shortcut errors.
