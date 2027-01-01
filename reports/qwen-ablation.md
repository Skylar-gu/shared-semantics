# Does removing a visibility cue impair belief answers?

Qwen2.5-14B-Instruct · Decoder output 20 · 31 December 2026 · Development only

**Erasure impaired English belief answers sharply. French and Mandarin showed small losses with intervals including zero.** Shuffling observations between stories impaired all three languages. All 130 losses from shuffling occurred when the assigned cue contradicted the story. These results establish sensitivity to a cue derived from two other languages. They leave the necessity of that cue in French and Mandarin unresolved.

## What changed?

The first two columns of results count strict observer accuracy before any edit. Losses count formerly correct answers that no longer beat both alternatives. The extra loss subtracts the number lost to the matched random edit, as a percentage of originally correct answers.

| Recipient | Clean pairs /56 | Clean answers /112 | Erasure losses | Random losses | Extra loss in percentage points, 95% interval | Correct after restoration /112 |
|---|---:|---:|---:|---:|---:|---:|
| English | 55 | 111 | 56/111 | 0/111 | 50.5 [47.7, 53.2] | 111 |
| French | 54 | 110 | 3/110 | 1/110 | 1.8 [0.0, 4.5] | 109 |
| Mandarin | 53 | 109 | 2/109 | 0/109 | 1.8 [0.0, 4.6] | 109 |

English performance fell from **56/56 to 1/56** when the observer saw the move. When the observer missed it, performance went from 55/56 to 54/56. A pooled mean can favor one answer, so this asymmetric change could reflect a bias toward treating the move as unwitnessed. In French the restored score includes one tie counted as an error. For all three languages, mover, physical and unrelated choices stayed stable on at least 105/112 prompts in each category during erasure. Only English passed the complete erasure screen.

### Shuffled cues

| Recipient | Lost among originally correct | Extra loss in percentage points, 95% interval | Correct after restoration /112 | Least stable control /112 |
|---|---:|---:|---:|---:|
| English | 52/111 | 46.8 [43.2, 50.0] | 111 | 102 |
| French | 34/110 | 30.9 [27.0, 35.2] | 109 | 109 |
| Mandarin | 44/109 | 40.4 [34.9, 45.5] | 109 | 105 |

The matched random control lost zero originally correct observer answers in each language. All three passed the shuffle screen. In a [post hoc breakdown](evidence/dec31/qwen-ablation/shuffle-conditions.csv), opposite cues accounted for 52/56, 34/56 and 44/55 losses on eligible examples, respectively. Mandarin includes two ties. Same-value donors lost 0/55, 0/54 and 0/54. A conflicting cue can override the original computation even if there are alternative routes to the answer.

Preference questions changed little. Their erasure accuracies went from 53 to 52, 99 to 98 and 96 to 95 out of 112 in English, French and Mandarin. English preference performance was already weak. The average preference perturbation was also smaller than the observation perturbation in every language. Direct access questions were sensitive to erasure in English (89 to 34) and Mandarin (54 to 25), with little change in French (108 to 107). Low starting accuracy limits interpretation. These one-witness tests cannot establish person binding, a shared belief computation or a purely semantic basis for the effect.

[Full counts and margins](evidence/dec31/qwen-ablation/counts.csv) · [Paired uncertainty and denominator sensitivity](evidence/dec31/qwen-ablation/effects.csv) · [Screen decisions](evidence/dec31/qwen-ablation/screens.csv)

## Design

For each recipient language, the other two supplied the four directions and their neutral values. We used 64 fit histories per source with both observation conditions, one ordinary question and no default English system message. At each position we normalized each source's mean seen-minus-missed contrast, then normalized their sum. The positions span the last predicate token through sentence punctuation. The two French noun tokens share one coordinate, each weighted by 1/√2.

**Erasure** replaces each coordinate with its pooled source mean, without reading the recipient's visibility label. **Shuffling** permutes each linked pair's coordinates across histories, preserving their distribution while breaking the association with the observation condition. Exactly half of shuffled prompts receive the opposite condition. Each edit has an orthogonal random control of the same requested magnitude per site and a restoration arm that reinstates the clean coordinates after BF16 rounding. Restoration measures numerical reversibility at this site.

The 56 seed-31 development histories have two versions each, giving **56 changed pairs and 112 observer answers per language**. Each pair changes the answers to the belief and direct access questions. The physical, mover and unrelated-object answers stay fixed. A separate form control replaces the observation sentence with a positive or negative preference and asks whether the person likes a song or concert. Its 56 pairs use the same yes/no options as the direct observation question. The development stories were previously examined. The French vocabulary now preserves *bleu marine* as one label and includes *écarlate*. All prompts omit the system message. These changes prevent direct comparison with older intervention rates.

A strict answer must beat both alternatives. A tie counts as wrong. The exploratory screen requires 80% observer and physical accuracy, 75% of clean observer pairs, and ≥101/112 stable choices separately for mover, physical and unrelated questions. Among originally correct observer answers, both the extra loss relative to random and the recovery relative to disruption need positive lower limits. Percentile intervals use 5,000 resamples of 28 linked history pairs. They condition on one fit and one random direction per position.

## Reproduction

The independent audit verified all 14,112 records. On observer answers the aggregate relative projection error was below 0.1% for each erasure and shuffle arm. The [runner](../experiments/qwen_ablation.py) saved predictions, all choice logits, edit coordinates and after-cast norms. The [independent recount](../experiments/qwen_ablation_report.py) checks strict answers, manifests, source exclusions, assignments and projections. With `PYTHONPATH=src` and `QWEN_PATH` pointing to the verified local snapshot, use fresh directories.

```bash
uv run --frozen python -m experiments.qwen_ablation --out runs/qwen-ablation-v1
uv run --frozen python -m experiments.qwen_ablation_report runs/qwen-ablation-v1 --out reports/evidence/dec31/qwen-ablation
uv run --frozen python -m pytest -q tests/test_qwen_ablation.py
```
