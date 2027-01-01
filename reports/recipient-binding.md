# Which visibility errors transfer across recipient languages?

1 January 2027 · Qwen2.5-14B-Instruct · Block 20 · Exploratory development experiments

**Putting the two objects together made the stationary-object answer more sensitive to visibility in every language. The individual errors depended strongly on how the question was presented.** Changing the donor language often reproduced the same error on the same text. Changing the language of that text gave much less agreement.

**A fixed multiplier passed a fresh Mandarin local screen.** A 1.421× Mandarin edit produced 165/175 strict switches, up from 100/175 at unit gain. Of those, 158 also preserved every control choice. [Fresh replication](#6-does-the-multiplier-generalize-to-new-mandarin-stories)

[Plan and decisions](../context/experimental-decisions.md#2027-01-01--recipient-language-replication-and-adaptive-tests) · [Original 15 French cases](french-15.md) · [French experiment](french-binding.md)

## 1. Does the destination effect replicate?

We extended the French experiment to English and Mandarin. A person moves one object. The observer sees the move in one version and misses it in the other. The observer's belief about the moved object should change, and their belief about the stationary object should stay fixed. We asked both questions separately. Each edit supplied the opposite observation state at the same four coordinates before the question. A control change means the selected answer about the stationary item changed. This includes errors and repairs.

We kept all 48 development layouts and 16 variants per layout. Within each layout, we varied the moved object, stationary object, observer name and destination occupancy. The 768 visibility pairs per recipient give 1,536 directed edits. Each side of the occupancy comparison has 768 attempts. The table uses the **recipient's own language as donor**. Intervals use 5,000 resamples of the 48 layouts, retaining all variants and translations together.

| Recipient | Changes with empty destination | Changes with occupied destination | Paired increase, percentage points (95% interval) | New strict losses choosing moved object's origin, occupied |
|---|---:|---:|---:|---:|
| English | 32/768 | 151/768 | 15.5 (8.6 to 23.2) | 61/62 |
| French | 40/768 | 161/768 | 15.8 (7.8 to 24.1) | 63/64 |
| Mandarin | 0/768 | 58/768 | 7.6 (3.6 to 12.8) | 26/27 |

Changing just the wording between saw and missed on unedited inputs also changed the stationary-object answer more often with an occupied destination. English went from 18 to 83 affected pairs, French from 22 to 90 and Mandarin from 0 to 51, out of 384 pairs per condition. In a post hoc subset where the stationary-object answer was already strictly correct for both visibility versions, local edits changed only 6/1,122 English, 22/1,132 French and 3/1,356 Mandarin answers. These are selected easier cases.

## 2. Are the same individual stories affected?

**Hold the recipient text fixed and change the donor language.** Of the control cases changed by any donor, all three donors changed the answer to the same letter on 171/190 English, 196/212 French and 52/86 Mandarin cases. A fixed mean vector with the intended sign supplied reproduced 169, 195 and 52 of those common changes respectively. Matched random edits changed 20, 29 and 12 choices across all 1,536 attempts in each language.

**Translate the recipient story and use a local donor for each.** This compares each underlying case directly, including both visibility directions. The intersection counts a changed control choice in both languages. The union counts a change in either. The exact column additionally requires the same physical box before and after the edit, in the same order.

| Recipients | Intersection / union | Exact transitions | Expected intersection under shuffle (95% reference range) | Raw p | Holm p |
|---|---:|---:|---:|---:|---:|
| English and French | 56/328 (17.1%) | 48 | 40.7 (26–55) | .025 | .074 |
| English and Mandarin | 17/224 (7.6%) | 11 | 18.1 (9–26) | .628 | 1.000 |
| French and Mandarin | 9/250 (3.6%) | 8 | 13.4 (5–24) | .831 | 1.000 |

The 5,000 shuffles exchange the six layouts within each of eight groups defined by vocabulary, mover and moved object. Each layout carries all 16 variants and both access states. This preserves general difficulty from occupancy and these factors. It breaks alignment of particular box assignments, option mappings, and other layout details. English–French agreement was suggestive. None of the three preselected comparisons met .05 after Holm correction. This does not establish language-specific mechanisms. Comparisons are conditional on two vocabulary groups, a single model and one set of directions per recipient. Even the fixed-vector comparison gave intersections of 59/340, 30/244 and 12/289. The [full table](evidence/jan01/recipients/agreement.csv) includes comparisons with the donor source held constant and the unedited wording contrast.

[All recipient counts](evidence/jan01/recipients/summary.csv) · [Paired effects](evidence/jan01/recipients/effects.csv) · [Replay](evidence/jan01/recipients/replay.csv) · [English audit](evidence/jan01/recipients/en-audit.txt) · [French audit](evidence/jan01/binding/audit.txt) · [Mandarin audit](evidence/jan01/recipients/zh-audit.txt)

## 3. Do repeated words or answer choices explain the effect?

The unedited comparisons motivated a six-form follow-up. We retained all 48 original layouts with both possible destinations, without substitutions. We rescored clean and fixed signed edits with the same two questions. Each cell gives stationary-object changes on **empty / occupied** destinations, with 96 attempts on each side. We recoded every letter to the actual box before comparing forms.

| One change from the original | English | French | Mandarin |
|---|---:|---:|---:|
| Original | 3 / 17 | 6 / 23 | 0 / 13 |
| Rotate answer letters, preserve box order | 7 / 24 | 13 / 25 | 0 / 16 |
| Reorder complete options, preserve letter mapping | 4 / 16 | 4 / 22 | 0 / 8 |
| Reverse initial object facts | 3 / 21 | 0 / 16 | 0 / 9 |
| Mention empty box before initial facts | 9 / 30 | 2 / 26 | 0 / 12 |
| Mention empty box after initial facts | 13 / 34 | 10 / 24 | 3 / 5 |

In the last two rows the destination has exactly one initial mention in either condition. Occupancy still predicts more changes in all six point comparisons. The Mandarin gap fell to 2/96 when the empty-box sentence came immediately before the move, with a paired interval spanning zero. The added sentence can draw attention or change interpretation. Equal mention counts weaken a repetition-only account but do not isolate object binding.

Reordering intact options preserved only **3/20, 3/29 and 2/13** of the original physical transitions. Reversing the initial object facts preserved 2/20, 3/29 and 0/13. In English, reordering options kept the total count at 20 while changing which cases contributed. The identity of an affected story is therefore fragile even within one language.

[By form and occupancy](evidence/jan01/box-controls/summary.csv) · [Paired intervals](evidence/jan01/box-controls/effects.csv) · [Trial table](evidence/jan01/box-controls/cases.csv)

## 4. Why did English donors work so well in Mandarin?

This question arose after the first experiment. With all 16 variants, the moved-object answer switched from missed to seen on 436/438 eligible English-donor trials but only 158/438 with a Mandarin donor. In the reverse direction it switched on 371/480 and 366/480 respectively. Mean requested lengths in the first direction were 53.85 and 37.85. The English edit was substantially larger. We tested this by exchanging intervention lengths while preserving each edit's direction.

We kept all 48 original Mandarin layouts, each with an empty and an occupied destination, without the lexical substitutions. That gives 96 changed pairs and 192 directed edits. The unedited observer was strictly right in both versions on 89/96 pairs. Eligibility requires the original recipient answer to be strictly correct and every donor language to score both access versions strictly correctly. A successful edit must make the alternative correct box strictly outrank *both* competitors. Ties fail. We also exchanged just the coefficient along the normalized fixed direction while keeping the rest of each donor edit unchanged.

| Direction and strength | Missed → seen /55 | Seen → missed /60 | Strict counterfactual answers on all 192 attempts |
|---|---:|---:|---:|
| English, original | 55 | 45 | 166 |
| Mandarin, original | 23 | 46 | 116 |
| Mandarin with English length | 55 | 47 | 169 |
| English with Mandarin length | 8 | 43 | 84 |
| Mandarin with English axial coefficient | 55 | 47 | 169 |
| English with Mandarin axial coefficient | 6 | 44 | 83 |

The full-length Mandarin edit recovered the English success rate on missed-to-seen cases. The reverse swap fell below the original Mandarin score. Length accounts for much of the apparent donor advantage, and the intervention direction still matters at shorter lengths. These trial-specific swaps use both donors. [Crossover results and paired intervals](evidence/jan01/crossover/summary.csv) · [Attempts](evidence/jan01/crossover/cases.csv)

## 5. Can one multiplier work without an English donor at inference?

We estimated a scalar from the 48 separate qualification layouts. We divided the mean English edit length by the mean Mandarin edit length on those Mandarin inputs, using only the missed-to-seen direction. This yielded **1.421**. We applied it to local Mandarin edits in both directions. We also tested a separate reverse multiplier of 1.095 derived in the same way. The model still receives the requested direction of change through the chosen donor state.

We reran both unscaled comparisons with the original four questions. This batch change moved the English missed-to-seen result from 55/55 to 54/55. Joint success requires an eligible strict switch and unchanged predictions about the other object, the mover and the true location. A stable answer may already be wrong.

| Intervention | Missed → seen /55 | Seen → missed /60 | Joint /115 | Stationary changes /192 | Strict counterfactual answers /192 |
|---|---:|---:|---:|---:|---:|
| English donor | 54 | 45 | 94 | 12 | 165 |
| Mandarin donor | 23 | 46 | 67 | 9 | 117 |
| Mandarin × 1.421 both ways | 55 | 54 | 102 | 13 | 181 |
| Mandarin × 1.421 forward, × 1.095 reverse | 55 | 47 | 96 | 12 | 171 |

The single multiplier increased strict switches from **69/115 to 109/115**. The increase was 34.8 percentage points (paired 95% interval 26.9 to 42.0). Joint success increased 30.4 points (21.5 to 39.1). Physical and mover answers stayed unchanged on 192/192 attempts per arm. The single multiplier also changed four more stationary-object choices in aggregate. The exact original histories contributed 54/57 successful eligible switches and the alternative destinations 55/58. The interval resamples 48 layouts and does not include uncertainty from estimating the multiplier or deciding to test it.

[Four-question results](evidence/jan01/gain/summary.csv) · [Differences](evidence/jan01/gain/differences.csv) · [Attempts](evidence/jan01/gain/cases.csv)

## 6. Does the multiplier generalize to new Mandarin stories?

We froze the multiplier at 1.4209741353988647 before scoring fresh development seed 147. We replaced all 16 names and 16 objects, randomized the layouts and answer mappings, and paired 96 Mandarin recipients one-to-one with 96 new Mandarin donors. All 960 prompts were distinct from the original Mandarin holdout and its 16-variant extension. We retained the original six box symbols and explicit one-move wording. The four directions still come from English and French. The gain used English and Mandarin qualification statistics. Only Mandarin donor and recipient stories are needed when applying this edit.

**The scaled intervention passed both 48-layout halves independently.** The unedited observer got both answers strictly right on 87/96 changed pairs. The 175 eligible directed edits require that the original observer was strictly right and the new local donor answered both versions correctly. This differs from the previous three-donor comparison.

| Outcome | First half | Second half | Total |
|---|---:|---:|---:|
| Unedited strict pairs | 44/48 | 43/48 | 87/96 |
| Original length | 54/86 | 46/89 | 100/175 |
| Scaled length | 82/86 | 83/89 | 165/175 |
| Scaled, all three control choices preserved | 80/86 | 78/89 | 158/175 |
| Scaled, unconditional strict counterfactual answers | 92/96 | 90/96 | 182/192 |
| Scaled, unchanged stationary-object choices | 92/96 | 89/96 | 181/192 |

The gain increased eligible switches by **37.1 percentage points** (95% paired interval 32.2 to 42.0). Missed-to-seen rose from 36/83 to 83/83 and seen-to-missed from 64/92 to 82/92. The matched random arm achieved 1/175 and the reverse and same-state edits each achieved 0/175. The mover and physical answers stayed fixed on all 192 scaled attempts, and no unrestricted top token copied the donor's correct code. The same-state edit kept all original observer choices fixed.

Changes to the stationary answer rose from 9/192 to 11/192. Strict losses rose from four to six. Repairs rose from five to eight. Strict correctness treats a top tie as wrong, so a change in correctness need not change the first-max choice. Neither the vocabulary nor the 96 links represent an independently sampled population. The 5,000 linked resamples condition on the chosen vocabulary and frozen gain. This is a local development screen on one model and prompt family. There was no search on this fresh panel.

[Screen and interval counts](evidence/jan01/fresh-gain/summary.csv) · [Trial outcomes](evidence/jan01/fresh-gain/trials.csv) · [Audit](../scripts/audit_fresh_gain.py)

## What can we conclude?

The evidence supports a transferable visibility cue and a recurring vulnerability when two objects share a destination. The specific mistakes depend strongly on wording and option presentation. A common cue, read by different downstream processes, remains a viable explanation. These one-witness experiments cannot show that languages share the computation assigning an observation to a particular person. They also cannot establish developmental order.

The first five studies used previously examined development layouts. The final Mandarin check used new stories after the gain was frozen. No locked or out-of-distribution examples were scored. The local Mandarin result does not qualify previously failed cross-language directions. Assessing those would require prospective source and recipient screens with the chosen magnitudes held fixed. Reader review of the new wording is pending.

## Verification and reproduction

The archived French and new English runs used the A100. Mandarin used the L40S. The new clean choices matched the original A100 anchors on 192/192 English and 191/192 Mandarin prompts. French matched on 191/192. Small differences can arise from changing batches or devices. The independent audits check raw logits, placements, labels and requested coordinates. Archived directions are tied to the original holdout by hash. [English controls](evidence/jan01/box-controls/en-audit.txt) · [French controls](evidence/jan01/box-controls/fr-audit.txt) · [Mandarin controls](evidence/jan01/box-controls/zh-audit.txt)

The commands below show the actual run IDs used by the dependent analyses. Start with the A100 holdout and French run in place and unused output directories. Run each GPU stage on the indicated device. Keep separate machine outputs together under the same run root for the CPU analyses.

```bash
export PYTHONPATH=src:. QWEN_PATH=/root/models/Qwen2.5-14B-Instruct HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2
for lang in en zh; do
    uv run --frozen python experiments/french_binding.py --target "$lang" --out "runs/binding-$lang-jan01-v1"
    uv run --frozen python scripts/audit_binding_raw.py "runs/binding-$lang-jan01-v1"
done
uv run --frozen python scripts/recipient_binding.py --out runs/recipient-binding-jan01-v1
uv run --frozen python experiments/binding_controls.py --targets en fr --out runs/box-controls-jan01-v1
uv run --frozen python experiments/binding_controls.py --targets zh --out runs/box-controls-jan01-v1
for lang in en fr zh; do
    uv run --frozen python scripts/audit_binding_controls.py "runs/box-controls-jan01-v1/$lang"
done
uv run --frozen python scripts/box_control_report.py runs/box-controls-jan01-v1 --out runs/box-controls-report-jan01-v1
uv run --frozen python experiments/mandarin_crossover.py --out runs/mandarin-crossover-jan01-v1
uv run --frozen python scripts/audit_mandarin_crossover.py runs/mandarin-crossover-jan01-v1 --out runs/mandarin-crossover-report-v1
uv run --frozen python experiments/mandarin_gain.py --out runs/mandarin-gain-jan01-v1
uv run --frozen python scripts/audit_mandarin_gain.py runs/mandarin-gain-jan01-v1 --out runs/mandarin-gain-report-v2
uv run --frozen python experiments/fresh_gain.py --out runs/fresh-gain-147-v1
uv run --frozen python scripts/audit_fresh_gain.py runs/fresh-gain-147-v1 --out runs/fresh-gain-report-147-v1
uv run --frozen python -m pytest -q
```
