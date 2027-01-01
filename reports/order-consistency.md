# Does translating the story add to option-order instability?

## What happened to the original 20?

In the earlier English comparison, 20 of 192 stationary-object answers changed under the visibility edit with each of two orderings. **16 changes disappeared and 16 appeared.** Four directed cases changed in both displays. Only three of those four had the same starting and ending box. This gives 3/36 exact matches among the cases affected in either display. It would be 3/20 if the question were how many original transitions survived.

I compared the same physical boxes in the [archived trials](evidence/jan01/box-controls/cases.csv), with both directions and both occupancy conditions linked to each of 48 parent layouts. The archive used a different fixed vector per recipient language. The [archived comparisons](evidence/jan01/orders/archive.csv) gave 7.0–9.3% exact agreement within languages across orders, and 3.3–4.5% across languages with different orders. All three family-adjusted intervals for that difference included zero. This motivated a six-order test with a single common edit.

## Design

We used Qwen2.5-14B-Instruct at decoder block index 20. The development panel comprises **96 changed pairs per language** from seed 147. Each pair has a seen and a missed version with different correct observer answers. We applied the edit in both directions for 192 attempts per display. These are the earlier Mandarin development layouts with translated objects and names for English and French. The English and French translations have no independent native review. We asked one question at a time, without demonstrations, a system message or repeated question.

The intended question asks where the observer believes the moved object is. The stationary question asks about the other object, which never moved. The other controls ask where the moved object really is and where the mover thinks it is. We permuted entire letter–box entries in all six orders. Neither the association between letters and boxes nor the pre-question story changed.

* **Common edit.** We projected the mean English and French seen-minus-missed contrasts onto the four aligned directions fitted on 64 pairs per language. We used the archived Mandarin recipient basis for all three languages. The French noun spans two tokens and receives equal weights scaled by 1/√2. The same signed vector is requested before all four questions and across all orders. Its sign uses the known visibility state. English and French contributed to its fit, so this is not a test of transfer to three unseen languages.
* **Local edit.** The opposite visibility state comes from a separate matched donor in the same language. Each recipient uses the directions previously fitted from the other two languages. The multiplier is 1 in English and French and the previously fixed 1.420974 in Mandarin. We hold donor order fixed. This is a separate check on whether the pattern depends on the choice of edit.

For exact agreement we compare the physical box before and after each intervention. The denominator counts cases where at least one of the two presentations changed. A tie uses original code order for this comparison. We also exclude all tied maxima in a sensitivity analysis. A strict target win always requires the counterfactual answer to outrank both competitors. A stationary change can repair an initially wrong answer, so stability and accuracy answer different questions.

Each pair of languages contributes 15 distinct order comparisons per language for the within-language estimate, six matched orders across languages, and 30 different-order comparisons across languages. The last and first estimates therefore cover the same order differences. Their denominators count **repeated comparisons**, not independent stories. Intervals jointly resample the 96 original layouts 5,000 times across conditions, languages, both visibility states and all orders. We use 98.33% intervals for the three primary comparisons together and descriptive 95% intervals elsewhere. The [decision log](../context/experimental-decisions.md) records the analysis sequence.

## The extra cost of translation

The table shows exact matches among the comparisons with at least one stationary change. The last column subtracts the within-language rate from the cross-language rate when both comparisons differ in order.

| Languages | Within, different orders | Across, same order | Across, different orders | Difference in percentage points [98.33% interval] |
|---|---:|---:|---:|---:|
| English–French | 76/1,078 (7.1%) | 24/207 (11.6%) | 59/1,094 (5.4%) | −1.7 [−3.7, +0.2] |
| English–Mandarin | 63/675 (9.3%) | 6/140 (4.3%) | 23/688 (3.3%) | −6.0 [−12.8, +0.1] |
| French–Mandarin | 65/977 (6.7%) | 11/201 (5.5%) | 32/1,002 (3.2%) | −3.5 [−5.8, −1.2] |

**French–Mandarin was the only primary interval entirely below zero.** That difference remained when excluding tied maxima (−3.8 points) and when requiring the same initial physical answer (−7.4). With local donors the differences in table order were −1.2, −6.5 and −3.4 points. The rates depend on how often each language changes an answer, so they do not establish that different internal mechanisms caused those changes.

For the intended question the equivalent different-order cross-language matches were 3,943/5,494 (71.8%), 4,424/5,571 (79.4%) and 4,155/5,467 (76.0%). This is agreement on the transition, including wrong transitions. The task has a prescribed correct switch, so high agreement here is compatible with several mechanisms.

[All agreement counts, intersections and sensitivity checks](evidence/jan01/orders/agreement.csv) · [Per-order counts](evidence/jan01/orders/orders.csv) · [Individual trials](evidence/jan01/orders/cases.csv)

## Why the number of changes can mislead

Across all six orders, **no directed case changed its stationary answer in all six** under the common edit. Of 192 directed cases, 58 English, 99 French and 42 Mandarin cases changed at least once. Of those, 40, 61 and 27 respectively changed in just one order. Changes were more frequent when the moved object ended in the stationary object's box. The counts for occupied versus empty destinations were 74 versus 12 in English, 113 versus 40 in French, and 54 versus 9 in Mandarin, each out of 576 repeated presentations. Occupancy was assigned across layouts here. The original 48-layout study varied it within the same stories.

Consider English with an occupied destination. Each direction covers 48 layouts × 6 orders.

| Edit | Stationary changes | Correct → wrong | Wrong → correct | Wrong → other wrong | Ties among changes |
|---|---:|---:|---:|---:|---:|
| Missed → seen | 37/288 | 1 | 33 | 1 | 2 |
| Seen → missed | 37/288 | 31 | 4 | 1 | 1 |

Under strict scoring, which counts ties as incorrect, adding visibility raised English stationary accuracy by 11.5 points and removing it lowered accuracy by 9.7. The difference was +21.2 points [95% interval +11.8, +31.3]. In the unedited stories, English already answered the stationary question 10.4 points more accurately when the observer saw the move. The edit largely tracks this pre-existing dependence on visibility. The stationary object's location is unchanged in the simulator, so either direction of dependence reveals a task weakness.

The corresponding edit contrasts were +3.5 points in French [−6.9, +13.5] and −9.0 in Mandarin [−18.4, −0.7]. On the original two-order archive they were +26.0, +16.7 and −10.4 points in English, French and Mandarin. The archived Mandarin interval included zero. These directional contrasts are exploratory.

[Repetition by occupancy](evidence/jan01/orders/repetition.csv) · [Losses, repairs and ties](evidence/jan01/orders/outcomes.csv) · [Direction and unedited comparisons](evidence/jan01/orders/directions.csv)

## Scores can move together while the winners differ

For each stationary question we subtracted the strongest competing letter's logit from the correct letter's logit. We measured how much the intervention changed this margin. A margin can drop by the same amount in two languages and cross zero in only one.

To look for agreement about specific layouts, we averaged each effect over orders for every story and direction. We removed group means separately by vocabulary bank, mover, moved object, destination occupancy and visibility. We shuffled layouts within the 32 resulting triples, keeping both directions together. We tested positive correlations in 5,000 shuffles and applied Holm correction to the six comparisons.

| Languages | Correlation of change frequencies | Correlation of margin shifts | Adjusted p for margin shifts |
|---|---:|---:|---:|
| English–French | .128 | .496 | .0012 |
| English–Mandarin | .204 | .117 | .701 |
| French–Mandarin | .124 | .026 | .701 |

No change-frequency correlation survived correction. The English–French margin association persisted under rank correlation (.481), dropping each layout in turn (.467–.552), and dropping each vocabulary bank (.465–.534). These are correlations of order-averaged effects. For a single pair of mismatched orders the English–French margin correlation averaged only .092 after centering on occupancy, visibility and order.

On the older two-order archive, with distinct edits per recipient and other vocabulary, residual margin correlations were .477, .427 and .460 in table order. English–French also reached .515 on the rotated-letter form. Mandarin agreement varies substantially between panels. This weakens any claim that a language pair intrinsically lacks a shared representation. Shared label assignments and box layouts remain possible explanations for positive correlations.

[Single-order correlations](evidence/jan01/orders/margins.csv) · [Shuffle tests](evidence/jan01/orders/alignment.csv) · [Influence and archival checks](evidence/jan01/orders/influence.csv)

## Averaging the six displays

We averaged the raw scores of each aligned answer letter across all displays before choosing an answer. We compared this rule with the mean performance of the six individual orders. Here a joint success requires a correct initial observer answer, the strict intended switch and three unchanged controls. All 192 directions count, including initially wrong answers. This metric can reward a stable but incorrect control.

| Language | Joint, individual orders | Joint, averaged scores | Improvement [95% interval] | Stationary change rate, individual → averaged |
|---|---:|---:|---:|---:|
| English | 886/1,152 | 160/192 | +6.4 points [+0.8, +12.2] | 7.5% → 8.9% |
| French | 749/1,152 | 152/192 | +14.1 points [+8.5, +19.6] | 13.3% → 6.8% |
| Mandarin | 968/1,152 | 175/192 | +7.1 points [+3.2, +11.0] | 5.5% → 1.6% |

Averaging improved the intended answer in all three languages. The reduction in stationary changes was clearest in French and Mandarin. The rule costs six presentations per answer. The [paired follow-ups](evidence/jan01/orders/followups.csv) label averaged scores as column a and individual-order performance as b. For the position comparison a means first and b means last.

## Does matching the answer letter explain the association?

The archive allows a stronger check than rotating both languages together. We kept the original English list and changed just the French one, then reversed those roles. For the stationary margin shift, with the same six-layout centering used above, English–French correlation was .508 when both lists used their original form.

| Change to one list | English original, French changed | French original, English changed |
|---|---:|---:|
| Rotate letters, preserve box positions | .534 | .330 |
| Rotate intact options, preserve letter–box assignments | −.099 | .069 |

Within English the corresponding correlations were .677 and −.063, and within French .694 and .000. Matching the letters alone does little to preserve the effect here. The position of the boxes appears to contribute substantially. This comparison uses one rotation on an already explored panel. It cannot identify whether the model relies on physical position, neighboring tokens or another feature of the list.

[All nine directed comparisons](evidence/jan01/orders/mismatch.csv)

## Moving the question after the list made position matter more

The English model already favored the last over the first correct option on unedited stationary questions. We tested whether asking the question after the list would reduce this bias. We swapped only the last two lines. All six orders, both access states and both observer questions were run again under both formats with and without the common edit, giving 9,216 predictions per language.

| Language | Last minus first accuracy, question before → after | Increase in gap [95% interval] | Strict success on both questions, before → after |
|---|---:|---:|---:|
| English | 18.0 → 27.3 points | +9.4 [+4.4, +14.3] | 70.1% → 59.5% |
| French | 2.6 → 39.6 points | +37.0 [+28.1, +46.1] | 56.9% → 36.5% |
| Mandarin | 2.1 → 12.2 points | +10.2 [+4.7, +15.9] | 79.3% → 82.2% |

Each position has 384 presentations. Strict two-question success requires the intended switch from a correct starting answer and the correct stationary answer both before and after the edit, over 1,152 presentations. The Mandarin change in this success rate was uncertain [−1.0, +7.2 points]. The larger first-to-last gap held in all languages. This result goes against the proposed remedy. The swap changes both the distance from the list to the answer and what the model knows when it reads the options.

The [placement table](evidence/jan01/orders/placement.csv) uses first minus last for its gap rows, the reverse sign of the table above. Rescoring the original format with two questions per story changed the batch composition, and English also changed GPU. The [replay check](evidence/jan01/orders/replay.csv) showed 99.2–99.9% agreement with the main run. All placement effects compare the two newly matched batches.

## Implication

For future development experiments, report individual-order and order-averaged performance side by side. Keep the question before the choices and distinguish stationary losses from repairs. A useful next test would vary box identity, display position and letter assignment independently on fresh layouts. The current evidence supports a transferable visibility cue with substantial dependence on the response format. It leaves open how the model assigns the cue to a person and whether that computation is shared.

## Local qualification on the original option order

Each half has 48 changed pairs and 96 directed attempts per language. Eligibility requires the recipient to start strictly correct and its donor to answer both versions strictly correctly. A joint win here requires a strict counterfactual win and all three controls to retain their choices. Stability is assessed on *all* 96 attempts per half. It must reach 87/96 in **each** half.

| Language | Clean pairs by half | Eligible wins | Joint wins | Stationary stable by half | Passed both halves |
|---|---:|---:|---:|---:|---|
| English | 43, 45 | 161/168 | 146/168 | 86, 89 | No |
| French | 38, 39 | 133/142 | 117/142 | 83, 85 | No |
| Mandarin | 44, 43 | 165/175 | 158/175 | 92, 89 | Yes |

Only stationary stability failed. No pooled rate or alternate ordering can override these results. The random and reverse controls won at most 1 eligible attempt per half. No unrestricted top token copied a donor's answer letter. All 3,840 Mandarin logit triples on the default listing matched the earlier unedited, local, same-state, random and reverse trials. This is a replay. The evidence does not qualify a multilingual local intervention or establish developmental order.

[Local gates](evidence/jan01/orders/gates.csv) · Independent audits for [English](evidence/jan01/orders/en-audit.txt), [French](evidence/jan01/orders/fr-audit.txt) and [Mandarin](evidence/jan01/orders/zh-audit.txt).

## Reproduction

Use the Qwen weights, prior axes in `runs/qwen-holdout-a100-v1` and environment in the [parent study](recipient-binding.md#verification-and-reproduction). All runs are development only. On the main run English and French used an A100 and Mandarin used an L40S. The first local model load ran out of memory while another study was active. A further process stopped before predictions. The same manifest resumed on the freed GPU. No completed trial was discarded. The question placement follow-up used the L40S for English and Mandarin and the A100 for French. Within each placement comparison both formats were rerun with identical batch composition.

```bash
export PYTHONPATH=src:.
root=runs/order-panel-v1
out=runs/order-report-v1
placement=runs/question-order-v1
uv run --frozen python experiments/order_panel.py --out "$root" --targets en fr zh --cpu-check
uv run --frozen python experiments/order_panel.py --out "$root" --targets en fr
uv run --frozen python experiments/order_panel.py --out "$root" --targets zh
mkdir -p "$out"
for lang in en fr zh; do
  uv run --frozen python scripts/audit_order_panel.py "$root/$lang" > "$out/$lang-audit.txt"
done
uv run --frozen python scripts/order_gates.py "$root"/{en,fr,zh} --out "$out/gates.csv"
uv run --frozen python scripts/order_report.py --run "$root" --out "$out"
uv run --frozen python scripts/order_residuals.py "$out"
uv run --frozen python scripts/order_influence.py "$out"
uv run --frozen python experiments/question_order.py --out "$placement" --targets en zh
uv run --frozen python experiments/question_order.py --out "$placement" --targets fr
uv run --frozen python scripts/question_report.py "$placement"/{en,fr,zh} --main "$root" --out "$out"
uv run --frozen python -m pytest -q
```

The audit reconstructs prompts and physical mappings, checks the saved requested projections, verifies file hashes and independently scores raw logits. The first study stores one shared edit table and the second saves requested projections per prompt. Neither logs realized post-addition vectors on every forward pass. Hardware, batching, wording, shared names, symbols, and the particular model can affect these results.
