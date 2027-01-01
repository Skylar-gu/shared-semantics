# Which answers require tracking a witness?

31 December 2026 · Independent CPU follow-up to [the audit](audit-2026-12-31.md) · Saved pilot and development records only

**Asking for a viewpoint changed answers where reality and belief conflict.** In English, “thinks” produced the requested belief in 302/768 such cases. “According to” produced it in 649/768. The Qwen one-witness panel can be solved by a cue alone. The stricter two-witness checks remain necessary.

## What the two-witness answers track

For each Apertus 15T history we independently reconstructed both people's beliefs from their access flags. We compared the saved color logits to the requested belief, the actual destination, the other witness, the last observation clause, anyone seeing and both seeing. The table counts only cases where the requested belief and reality differ. They split into the three columns shown. A tied score supports neither answer. Each row has 96 histories, two orders, two assignments of the other person's access and two queried witnesses.

| Language | Question | Belief | Reality | Ties | Total |
|---|---|---:|---:|---:|---:|
| English | Thinks | 302 | 446 | 20 | 768 |
| English | According to | 649 | 101 | 18 | 768 |
| French | Thinks | 337 | 401 | 30 | 768 |
| French | According to | 464 | 285 | 19 | 768 |
| Mandarin | Thinks | 128 | 550 | 90 | 768 |
| Mandarin | According to | 546 | 182 | 40 | 768 |

When the two witnesses differed, English viewpoint chose the requested person's belief 661/768 times, the other person's 84 times and tied 23 times. On the 384 cases where following the last observation would disagree with the requested person, the corresponding counts were 342, 34 and 8. This evidence for person sensitivity concerns one wording. The [full breakdown](evidence/dec31/audit-controls/roles.csv) also reproduces the audit's choice-order counts on all 1,536 questions per cell. The [qualification report](part2-series.md) retains the original paired gates.

## How much of the name-swap result depends on eligibility?

In a separate two-object task a swap changes **both** witnesses' answers. The archived Apertus 15T experiment replaced the name positions with states from the same history's counterfactual. There are 384 changed pairs per language from 96 histories, two orders and two questions, giving 768 directed edits. Every counterfactual win requires a strictly greater score. The columns vary which unedited answers qualify. Each cell gives paired replacement versus random control.

| Language | Original eligible pairs, directed scores | Strict eligible pairs, directed scores | All directed scores | All-case advantage, 95% interval |
|---|---|---|---|---|
| English | 340 vs 40 of 356 | 326 vs 37 of 340 | 554 vs 235 of 768 | 41.5 pp [33.5, 49.7] |
| French | 258 vs 36 of 278 | 240 vs 21 of 246 | 505 vs 278 of 768 | 29.6 pp [21.6, 37.6] |
| Mandarin | 313 vs 40 of 330 | 297 vs 33 of 304 | 540 vs 241 of 768 | 38.9 pp [32.7, 45.4] |

The historical eligibility rule accepts first-option ties if they select the right answer on both versions. Strict eligibility requires both margins positive and retains some observations from just 59 English, 37 French and 62 Mandarin histories. All-case accuracy can include a model that already preferred the counterfactual. Requiring a strict change from an initially correct answer gives 340 vs 37 of 554 for English, 244 vs 21 of 507 for French and 308 vs 33 of 536 for Mandarin. The swap remains effective relative to random edits. This is a same-story intervention in one language. The [intervals](evidence/dec31/audit-controls/swaps.csv) use 5,000 paired whole-history bootstrap draws, preserving both assignments, both queries and both clause orders.

## One witness and cross-language agreement

A rule returning the destination when seen and the starting location otherwise solves all 96 changed pairs of the Qwen pilot and every pair in the original Apertus [two-box anchor panels](evidence/dec31/audit-controls/anchors.csv). No person selection is needed. The unedited English 210B model got 34/96 pairs with first-option tie breaking and 26/96 strictly. It tied on 19/192 individual questions.

At Qwen block 20, we compared the same 96 pilot histories and both access states at observation punctuation. The unrelated contrast compares the 48 histories mentioning the mover first with the other 48. This estimates an association because mention order varies between histories. It is not a controlled edit of name order within each history.

| Template and contrast | EN–FR | EN–ZH | FR–ZH | Norms EN, FR, ZH |
|---|---:|---:|---:|---|
| Explicit visibility | .811 | .813 | .803 | 34.2, 30.4, 33.4 |
| Explicit mover first | .763 | .738 | .650 | 5.1, 5.5, 6.8 |
| Paraphrase visibility | .565 | .822 | .531 | 38.0, 29.6, 39.9 |
| Paraphrase mover first | .677 | .766 | .669 | 5.6, 6.0, 7.5 |

The [unrelated direction](evidence/dec31/audit-controls/geometry.csv) is shorter and sometimes aligns better. Cosine alone cannot establish specificity.

For Qwen block-20 translated donor replacement, [all 448 recipient prompts per direction](evidence/dec31/audit-controls/reused.csv) match the seed-31 vocabulary challenge by checksum. The six directions reuse 56 histories in 28 reciprocal donor pairs. The edit strictly favored the counterfactual in 668/672 answers, including 648/652 switches from a strictly correct original. The [donor-qualified result](part2-series.md) is 576/580, imposing both donor states correct in both languages. These are development results on reused examples. The new overlap check can reject either shared world IDs or repeated prompt hashes on prospective panels.

## Does a decoder miss because the cutoff shifts?

We reconstructed the original block-15 English ridge scores for one-witness stories. On each target language, we then subtracted the mean class-score difference estimated from the other 48 histories. The two folds use alternate identity-pair groups, keeping both variants together. This diagnostic uses unlabeled target scores and known class balance. It leaves the fitted direction unchanged. The final column asks whether that direction ranks the two versions of each story correctly, regardless of threshold. With the direction fixed, it bounds the number of possible both-correct pairs from above.

| Apertus | Target | Frozen belief pairs | Recentered belief pairs | Correct ordering |
|---|---|---:|---:|---:|
| 210B | English | 91 | 88 | 96 |
| 210B | French | 48 | 47 | 48 |
| 210B | Mandarin | 3 | 48 | 48 |
| 15T | English | 84 | 79 | 95 |
| 15T | French | 3 | 25 | 58 |
| 15T | Mandarin | 4 | 20 | 57 |

All entries are out of 96 changed pairs. The Mandarin 210B result shows how much a shifted cutoff can obscure, yet no cutoff can recover the 48 misordered pairs. All six visibility readouts stay at 96/96. These [scores and offsets](evidence/dec31/audit-controls/threshold.csv) concern an external reader. They cannot date causal interchange.

## Reproduction

Run from the repository root with a fresh output directory. The script checks historical summaries against per-example logits and recalculates both geometric contrasts and the English ridge scores from archived states. It reads no locked or out-of-distribution examples.

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python scripts/audit_competing_rules.py --out runs/competing-rules-replay
uv run --frozen pytest -q tests/test_audit_controls.py
```

[Audit script](../scripts/audit_competing_rules.py) · [Metrics](../src/shared_computation/audit_controls.py) · [Regression tests](../tests/test_audit_controls.py) · [Output hashes](evidence/dec31/audit-controls/status.json)
