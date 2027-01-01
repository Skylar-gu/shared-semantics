# Did Qwen move toward the destination when it kept the original answer?

Qwen2.5-14B-Instruct · Block 20 · Development analysis

The [32-verb study](negation.md) removed the part of the seeing edit aligned with the average affirmative-minus-negative contrast. We then tried to make an observer who missed the move answer as if she had seen it.

**Of the 148 unsuccessful edits, 147 left the answer at the original box.** If the key moved from red to blue, that means the model still picked red. The original colour varied across stories. Only one answer went to the third box.

| Language | Initially correct | Original box | Destination | Third box |
|---|---:|---:|---:|---:|
| English | 55 | 55 | 0 | 0 |
| French | 54 | 52 | 1 | 1 |
| Mandarin | 53 | 40 | 13 | 0 |
| **Total** | **162** | **147** | **14** | **1** |

The counts pool translations of the same 56 changed story pairs. There were no ties. The unrestricted top token agreed with the letter choice in all 162 cases. See the [score table](evidence/negation-margins/margins.csv) for the rows marked `add`, `minus_mean` and `eligible`.

**The destination gained ground in 119 of the 147 stories where the answer stayed put.** In 20 it lost ground and in eight the score gap was unchanged. For example, a gap of −20 means the original box leads by 20 logit units. If the gap rises to −12, the destination has gained eight units and the original box still wins. The gap compares two answer letters and is not a calibrated probability.

![Destination minus original score before and after each edit](evidence/negation-margins/margins.png)

## How close were those 147 answers to switching?

These rows include only trials still choosing the original location after the edit. The groups were selected after scoring. Before and after are mean destination scores minus original-location scores.

| Language | Destination gained | Before | After | Closest gap after |
|---|---:|---:|---:|---:|
| English | 36/55 | −25.35 | −24.90 | −14.00 |
| French | 43/52 | −24.49 | −22.40 | −1.25 |
| Mandarin | 40/40 | −19.51 | −11.46 | −0.75 |

Only six of the 147 ended within two score units of the original answer. On those same 147 prompts, the full seeing edit produced 131 strict switches to the destination. The French exception that chose the third box instead still favored the original over the destination by 17.75 units.

## Did the edit favor the new box or weaken the old one?

Here we include every initially correct answer in the missed-to-seen direction. The third option gives a common reference. A positive change in the destination's score relative to that option means the destination became more competitive. A negative change in the original's score means the original weakened. The last column uses the full edit on the same histories.

| Language | Eligible | Destination vs third, change | Original vs third, change | Net gain | Full edit gain |
|---|---:|---:|---:|---:|---:|
| English | 55 | −0.50 | −0.95 | +0.45 | +33.82 |
| French | 54 | +1.44 | −0.80 | +2.24 | +48.75 |
| Mandarin | 53 | +6.74 | −5.33 | +12.07 | +40.00 |

In English the original weakened slightly more than the destination. In Mandarin both movements helped the destination. The third box is itself a model prediction, so these are relative comparisons.

The observer-only follow-up used a different batch layout. In the same language order, the remaining edit gained 0.38, 2.17 and 12.33 units. Eight random verb differences applied alone averaged 0.03, 0.16 and 0.66. Eight rotations of the original seeing edit that matched the remaining edit's length and angle averaged 5.38, 11.65 and 31.33. Removing the specific 32-verb component weakened the destination more than those rotations, even where few choices changed. [All score summaries](evidence/negation-margins/margins.csv) and [paired comparisons](evidence/negation-margins/comparisons.csv) include both edit directions. [Figure PDF](evidence/negation-margins/margins.pdf)

## What happens when we put the pieces back together?

The [earlier standalone test](negation.md) applied the 32-verb average at its measured length or scaled to the length of the full seeing edit. Here we separately applied the **exact portion of the seeing vector that was removed**. Its length was 37.2 in English, 48.3 in French and 31.5 in Mandarin. The original verb averages had lengths 49.8, 68.0 and 57.1. The removed part and the remainder add up to the full seeing edit.

| Edit | English, missed → saw | French, missed → saw | Mandarin, missed → saw | All, missed → saw | All, saw → missed |
|---|---:|---:|---:|---:|---:|
| Exact removed part | 0/55 | 1/54 | 0/53 | 1/162 | 83/168 |
| Remainder | 0/55 | 1/54 | 13/53 | 14/162 | 156/168 |
| Both together | 39/55 | 54/54 | 53/53 | 146/162 | 159/168 |

In 132 of the 146 successful missed-to-seen edits, neither piece alone produced the desired answer. In the reverse direction that happened in only 2 of 159 successes. For the full edit, 136/162 and 140/168 successes respectively also kept the three control choices unchanged. The effect of the two parts together exceeds the sum of their separate score gains when adding visibility. For example, each part raised the English destination score relative to the original by about 0.45 units. Together they raised it by 33.82.

**A large combined effect also appeared in the control.** We split the same full vector along a random direction, matching the lengths and the angle between the two pieces. In that split neither piece alone worked for 103/146 successful missed-to-seen edits. The excess of joint over separate score gains was 32.92 versus 30.01 for the control in English, 45.76 versus 45.27 in French and 27.13 versus 10.09 in Mandarin. These compare one matched split per language. The contrast is largest in Mandarin. The large combined effect alone cannot identify a specific negation mechanism.

The model response depends strongly on which way the edit goes. The reverse result for the removed part also varied sharply across languages, with 51/56 successes in English, 32/56 in French and 0/56 in Mandarin. We cannot infer a universal default location or that the model needs an explicit negation signal for ordinary belief reasoning.

[All edit outcomes](evidence/negation-margins/parts.csv) · [Overlap and score interactions](evidence/negation-margins/interaction.csv)

## Methods and checks

We used the corrected seed-31 development prompts with the original 32-verb and seeing fits. There were 56 changed pairs in each language, 112 directions per language, with 162 eligible missed-to-seen and 168 eligible seen-to-missed trials across languages. Correctness requires a strict win over both alternatives. Stable controls compare the mover, physical and unrelated choices with the corresponding unedited predictions. Each of these control questions has zero changed pairs. The margin analyses describe reused data and are exploratory. We resampled 28 linked history pairs per language 5,000 times for comparisons, averaging repeated random draws within each history first. The intervals condition on the chosen verbs and random directions. The matched split in the new experiment uses the original seed-30 control direction.

Both prior audits reproduced the saved tables. We ran 8,064 prompt and edit combinations in the decomposition experiment, including 5,376 repeated combinations to check replay. All 5,376 reproduced the three saved logits exactly. [Score analysis](../experiments/negation_margins.py) · [Experiment](../experiments/seeing_parts.py) · [Independent audit](../scripts/audit_seeing_parts.py)

Use the original parent directories, a verified local snapshot and fresh output IDs.

```bash
source env.sh
export PYTHONPATH=src:. QWEN_PATH=/root/models/Qwen2.5-14B-Instruct HF_HUB_OFFLINE=1
uv run --frozen python -m experiments.negation_margins --out runs/margins-replica
uv run --frozen python -m experiments.negation_margin_plot runs/margins-replica/trials.csv --out results/margins-replica
uv run --frozen python -m experiments.seeing_parts --out runs/seeing-parts-replica
uv run --frozen python -m scripts.audit_seeing_parts runs/seeing-parts-replica --out results/margins-replica
```
