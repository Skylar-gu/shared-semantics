# Apertus across six training checkpoints

[Three-page PDF](evidence/development/apertus.pdf) · [Full counts](evidence/bridge/box.csv) · [Paired changes](evidence/bridge/box-changes.csv) · [Study design](bridge.md#when-did-apertus-clear-the-original-two-box-task)

## When can Apertus answer both versions of a story?

![Paired observer scores at the six sampled ages](evidence/development/pairs.png)

The 96 histories were identical at each age. The observer saw the move in one version and missed it in the other, changing the correct location in all 96 pairs. In English, 42 pairs went from wrong to right between 10.172T and 11.852T. At the next checkpoint, 25 went from right to wrong and none improved. The paired change was −26.0 percentage points, with a 95% history bootstrap interval of −35.4 to −17.7. English regained 23 pairs at 15T.

The first sampled English pass at 11.852T cannot identify a permanent transition. French passed at 10.172T and at all three later samples. Mandarin scored 95/96 at 13.952T but got only 135/192 physical answers right at that age. The physical screen requires 154.

## What was already present early in training?

![Visibility readout and belief answers across languages](evidence/development/availability.png)

At 210B, a classifier recovered whether the observer saw the move in all 192 stories per language. At that same age, Apertus answered 130 English, 123 French and 99 Mandarin belief questions correctly. Reading a signal from the story and applying it to a belief question are different tasks. A classifier can exploit the literal wording of who saw the event. The comparison leaves open when Apertus used that information.

## Do examples help at every age?

![Effect of two worked examples in each language](evidence/development/examples.png)

The effect varies substantially even for fixed demonstrations. In English, two examples at 4.2T gave 96/96 observer pairs with only 152/192 mover answers correct. At 15T, adding those demonstrations cut English observer accuracy from 94 to 49 pairs. Example order, length and identity are bundled in this comparison. It is separate from the [two-move Qwen study](two-move-icl.md).

The x-axis uses the sampled token counts. Lines only connect observations. Labels round trillion-token values to two decimal places. Scores retain the original answer-order tie break. The English decline from 96 to 71 survives counting ties as errors. Intervals quantify variation across histories with the checkpoint fixed. Reproduce with `uv run --frozen python -m experiments.development_figures`.
