# Can the intervention change just one belief?

Qwen2.5-14B-Instruct · Block 20 · Development evidence · 30 December 2026

**Protecting all three control questions during training repaired an English side effect. Its effect on alternate wording depended heavily on patch strength.** In English, success on the intended question while preserving every other answer rose from 62/96 to 89/96 eligible edits. Under alternate wording the same fitted directions produced just 18/96 target hits on the matched sample. A full residual contrast still gave 92/96. Scaling up the learned contrast restored English target accuracy in a separate exploratory check.

![Joint performance under the two training losses and target performance across wordings](evidence/selectivity.png)

The left panel requires the requested change and all three controls to succeed together. The middle panels measure the requested change alone on cases eligible under both wordings. The right panel includes all alternate-wording eligible cases. Vertical lines show 95% bootstrap intervals. Every donor and recipient here uses the same language.

## Why recheck specificity?

An [independent audit](specificity-audit.md) compared the previous full-rank intervention with the predictions from actually changing the sentence. Of the 53 unrelated answers altered by the intervention, 47 matched what Qwen said after the text edit. The simulator says these answers should remain constant. Both facts matter. The patch can reproduce an existing mistake in how the model responds to a story.

The patch changed only 4/244 unrelated predictions where the unpatched model was correct on both versions. This easier subset was selected after inspection. In 45/53 changes, both objects ended up in the same box. The correlation motivates a balanced test of location overlap. It cannot establish the cause.

## One-move ablation

For each language separately, start with the mean seen-minus-unseen contrast on 64 fit worlds. Fit one unit direction per position from the last visibility subtoken to event punctuation, four positions in English and Mandarin and five in French. Each direction receives its own projection of a different world's counterfactual contrast. All shifts occur before the question. No model weights changed.

Both runs used 32 AdamW updates at 0.001, four target edits per update and one seed. The first loss penalized changes to the model's clean distribution over answer codes for the unrelated object. The second added identical penalties for the mover and physical fact, increasing the batch from 8 to 16. Each penalty has weight two. Clean errors can be preserved by this objective. The second run was motivated by the first run's results and uses the same development set. This comparison is exploratory.

| Criterion | English | French | Mandarin |
|---|---:|---:|---:|
| Eligible target hits, first fit | 95/96 | 98/100 | 94/99 |
| Eligible target hits, all controls | 94/96 | 99/100 | 92/99 |
| All target hits, all controls | 110/112 | 111/112 | 103/112 |
| Mover preserved, first fit | 80/112 | 112/112 | 112/112 |
| Mover preserved, all controls | 112/112 | 112/112 | 112/112 |
| Physical preserved, both fits | 112/112 | 112/112 | 112/112 |
| Unrelated preserved, first fit | 104/112 | 108/112 | 93/112 |
| Unrelated preserved, all controls | 106/112 | 104/112 | 96/112 |
| Joint success, first fit | 62/96 | 94/100 | 77/99 |
| Joint success, all controls | 89/96 | 92/100 | 80/99 |

An eligible edit requires correct unpatched recipient and both donor observer predictions. Joint success additionally requires all three control predictions to remain unchanged, including any pre-existing errors. On the second fit, norm-matched noise got zero eligible hits in every language and reversed shifts got one in Mandarin. No donor target code was the unrestricted top token on the targeted edits. With the all-control fit, wrong-to-right versus right-to-wrong changes on unrelated questions were 5 vs 1 in English, 5 vs 3 in French and **1 vs 15 in Mandarin**.

The English improvement in joint success was 28.1 percentage points (paired 95% interval 20.0 to 36.0). French and Mandarin changes were −2.0 and +3.0 points, with intervals spanning zero. Each language had 56 development worlds arranged in 28 reciprocal donor pairs. The bootstrap resampled those pairs 5,000 times, preserving both visibility directions and using matched rows. [First fit](evidence/first-fit.json), [all-control fit](evidence/protected.json), [paired changes](evidence/fit-comparison.json).

## Wording transfer

Freeze the second fit. Change the observation verbs while preserving event semantics, people, answer mappings and prompts outside the observation cue. English uses “witnesses” and “misses”, French uses forms of “assister à”, and Mandarin uses “目睹了” and “错过了”. Negation, token counts and lexical familiarity can also vary. Independent language review is pending.

| Matched target cases | English | French | Mandarin |
|---|---:|---:|---:|
| Learned, original | 94/96 | 96/97 | 89/96 |
| Learned, alternate | 18/96 | 76/97 | 23/96 |
| Full, original | 90/96 | 95/97 | 92/96 |
| Full, alternate | 92/96 | 82/97 | 92/96 |

The difference between the learned and full patches' drops was 81.3 points in English, 7.2 in French and 68.8 in Mandarin. These compare the **intersection** of eligible cases. On all 56 worlds, unpatched alternate-wording pair scores were 52, 52 and 50 respectively. Basic behavioral competence persisted. The measured effect therefore depends on which representation is changed. Full contrast shifts also carry more information, including lexical differences. [Matched comparisons and uncertainty](evidence/wording-gap.json).

## Matching patch strength

For each alternate-wording donor, compare two directions at two magnitudes. Use one scale factor across the entire span. Scaling changes neither the direction nor the relative contribution of each token. Match the norm of the learned patch to that donor’s full contrast, then run the converse comparison. No basis was retrained. This post hoc diagnostic uses every case eligible on alternate wording, a different denominator from the matched comparison above.

| Target hits on alternate wording | English /100 | French /100 | Mandarin /96 |
|---|---:|---:|---:|
| Learned direction at projected size | 19 | 79 | 23 |
| Full direction reduced to projected size | 0 | 8 | 0 |
| Full direction at full size | 95 | 85 | 92 |
| Learned direction increased to full size | 100 | 98 | 93 |
| Increased learned patch with all controls preserved | 93 | 93 | 77 |

The median multiplier was 3.06 in English, 1.93 in French and 3.34 in Mandarin. Increasing the learned shift restored target success, while shrinking the full shift greatly reduced it. Direction matters too, especially at the smaller magnitude. The experiment shows that a failure at the original scale is insufficient evidence for lost semantic information.

The larger intervention preserved unrelated answers on 105, 107 and 95 of 112 prompts respectively. It preserved every physical answer but changed four Mandarin mover answers. Increasing strength can cause unwanted changes. The large patch could exploit steering and has not been validated on independent data, with an equally large random control, or in a joint causal intervention. [Matched magnitudes and intervals](evidence/norms.json).

## Two-event stress test

The first fit was frozen before this stress test. This intervention asks whether changing visibility for one event changes the queried belief about its object while sparing the other object's belief. We adapted 48 separate two-event development histories. One person moves two different objects, the other observes exactly one move in the base version. Toggle the targeted observation only and test both directions. Each target and its control share the same intervention. These are related comparisons across the same histories.

| Event | Measure | English | French | Mandarin |
|---|---|---:|---:|---:|
| First | Clean pairs | 14/48 | 17/48 | 15/48 |
| First | Learned eligible hits | 3/16 | 7/21 | 4/16 |
| First | Full eligible hits | 3/16 | 6/21 | 4/16 |
| Second | Clean pairs | 32/48 | 21/48 | 23/48 |
| Second | Learned eligible hits | 3/54 | 6/31 | 2/35 |
| Second | Full eligible hits | 41/54 | 18/31 | 24/35 |

No event reached 36/48 clean pairs in any language. The eligible samples can be very small and selected. These results identify a behavioral difficulty and cannot establish incompatible causal mechanisms. [Outcomes, shams and wrong-object edits](evidence/binding.json).

## What happens when the other move is visible?

As a separate behavioral check, cross the two visibility flags on all 48 development histories. Every target event now has 96 pairs because the other event can be seen or unseen. Cross two more factors, naming the object in each visibility clause and adding a reminder to use the last observed position. None of the 24 language × event × wording conditions reached 72/96 pairs. The best was English under the original wording for the second event, 65/96. French first-event pairs improved from 36 to 52 under the hint alone, while Mandarin second-event pairs fell from 45 to 32. The reminder did not generally rescue the task.

With original wording Qwen answered 568/576 seen cases and 252/576 unseen cases correctly. In the 324 unseen errors it chose the actual destination 267 times and the third box 57 times. The model's choice often depends on **whether the observer saw the other object move**, even though this leaves the correct answer unchanged.

| Target move missed | Other move missed | Other move seen |
|---|---:|---:|
| Correct belief | 157/288 | 95/288 |
| Actual destination | 100/288 | 167/288 |
| Third box | 31/288 | 26/288 |

In paired stories the other observation changed 71 correct answers to errors and repaired 9. The 21.5 percentage point drop has a descriptive 95% interval of 16.3 to 27.1 points, resampling 48 histories with languages and event indices together. This post hoc effect is consistent with confusion about which event was seen. A global cue, token length and location overlap also remain possible explanations. The comparisons use repeated observations of the same worlds. [Factorial results](evidence/cue-summary.csv) and [paired changes](evidence/cue-effects.json).

## Decision and reproducibility

Keep cross-language transport gated. The monolingual target effect, especially on one move, does not demonstrate correct role assignment or algorithmic equivalence. Mandarin selectivity and two-event competence fail. No test or OOD predictions were used. A useful next test would balance co-location independently of event order and vary the other observation while holding the queried observation fixed. Require a predeclared scale from fit data, matching high-magnitude random controls, independent language review and clean performance across both event indices before testing transfer.

[Run commands](../REPRODUCING.md#selectivity-follow-up) reproduce the local, frozen Qwen setup from the pilot. Fits used one L40S, BF16 model weights and FP32 bases. Across languages the first objective peaked at 34.42 GB allocated and 36.01 GB reserved. The all-control version peaked at 39.12 GB allocated and 43.25 GB reserved. All-control training took 13.5–18.4 seconds per language, excluding model loading, donor extraction and evaluation. The cue experiment scored 4,608 prompts. Checkpoints, fit traces, run manifests and individual predictions are under the ignored runs directory. Small reviewed outputs are under [evidence](evidence/).
