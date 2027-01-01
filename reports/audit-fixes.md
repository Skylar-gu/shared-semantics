# What changed after the December 31 audit?

[Original audit](audit-2026-12-31.md) · [Study decisions](../context/experimental-decisions.md) · [Part 2 report](part2-series.md)

**An intervention using only the other two languages impaired ordinary English belief answers. The corresponding erasures were inconclusive for French and Mandarin.** Giving a conflicting cue changed answers in all three languages. The original task allows a shortcut that maps a single observation flag to the old or new location. Person-specific multilingual belief computation remains open.

**The fresh Qwen study qualified 0/6 directions.** English and French edits disturbed answers about the untouched object. In Mandarin, English and French donors produced more switches than the local donor, which failed the minimum switch rate. In the separate English Apertus two-witness test, the independent donor changed both beliefs in 0/335 eligible attempts.

[Fresh Qwen results](#a-fresh-one-witness-test-with-no-english-system-message) · [Two-witness experiment](#can-an-edit-switch-which-person-saw-the-move) · [Training checkpoints](#what-the-pretraining-series-can-establish)

All results here are development or pilot results. There were no locked or out-of-distribution evaluations. A strict win requires the new correct answer to beat every other choice. Ties fail. A stable control can be correct or wrong.

## Audit findings and checks

| Audit item | What changed | Where to verify |
|---|---|---|
| 1 · Cue shortcut | Counted success of the single-cue rule and evaluated both assignments of access to two people. A one-witness success supports cue compatibility only. | [Competing explanations](audit-controls.md) |
| 2 · Removal | Removed four aligned coordinates, perturbed an orthogonal direction at matched strength, and restored the original projections. Added direct-access and preference questions. | [Ablation](qwen-ablation.md) |
| 3 · Binary transfer | Compared real Apertus maps with three shuffled correspondences and a fixed signed vector. Recomputed their requested projections without the fitting code. | [Map checks](part2-series.md#do-the-fitted-maps-matter) |
| 4 · Polarity | Recounted all archived contrasts and ran the corrected palette on the same histories. Separated predicate and following tokens. | [Paired correction](evidence/dec31/polarity-version-check.csv) |
| 5 · Similarity | Computed alignment and norm for mover mention order in the same histories. The unrelated contrast can align about as well as visibility. | [Baseline geometry](evidence/dec31/audit-controls/geometry.csv) |
| 6 · Reality bias | Compared competing rules on the exact cases where they give different answers, retaining ties. | [Two-witness rule counts](evidence/dec31/audit-controls/roles.csv) |
| 7 · Independence | Omitted the default English system message in both new Qwen interventions and verified the entire decoded wrapper. Each target's directions use the other two languages exclusively. | [Erasure tests](../tests/test_qwen_ablation.py) · [Transfer tests](../tests/test_qwen_holdout.py) |
| 8 · Reuse | Verified 448/448 old prompts per direction were reused. Created 96 fresh, one-to-one recipient and donor pairs with disjoint roles, objects, symbols and option letters within each match. Reserved different people and objects for qualification and validation. | [Panel generator](../src/shared_computation/holdout.py) · [Split analysis](../scripts/qwen_holdout_split.py) |
| 9 · Denominators | Counted unconditional, strictly eligible, original-eligibility and initially correct results. English swap versus random dropped to a 41.5 percentage point advantage on all 768 edits. | [Swap audit](evidence/dec31/audit-controls/swaps.csv) |
| 10 · Language and measurement | Added a blind French packet, tested visibility reversals, separated strict ties from first-choice scoring and cross-fitted the target threshold. No social-specificity claim follows from the screen comparison. | [Review forms](review/README.md) · [Translation audit](african-prompt-audit.md) · [Thresholds](audit-controls.md#does-a-decoder-miss-because-the-cutoff-shifts) |

## What cue removal establishes

We reused 56 development histories, two visibility states each. The Qwen erasure moved the four coordinates to their means on the two source languages. The extra losses over matched random edits were **50.5 percentage points in English**, 1.8 in French and 1.8 in Mandarin. Only the English interval excluded zero. English lost almost exclusively on seen stories. The source mean could favor the missed answer. The restoration check tests numerical reversibility at the same positions. A weak effect at these sites leaves other routes open.

After shuffling coordinates between matched histories, 52/111, 34/110 and 44/109 originally correct answers were lost, respectively. All 130 losses were on conflicting cues. This result is consistent with a shared signal. Its causal role during ordinary processing may vary by language. The [full recount](qwen-ablation.md) includes the preference and control results.

## What the corrected French prompts change

The historical renderer split *bleu marine* at the space. This created separate *bleu* and *marine* labels, shifted *lavande*, and omitted *écarlate*. Version 2 uses whole terms. It changes 424/448 French recipient texts but leaves every option letter, answer and history intact. New calibration and polarity runs use version 2. Analyses tied to a parent calibration recover its exact version by digest. An unknown digest stops replay.

We audited all 2,352 prompt records in each polarity run. The regular historical Qwen wrapper stayed fixed here to isolate the palette. The direction is frozen from the earlier study. The following counts are pairs with both answers strictly correct, out of 56 changed pairs each.

| French observation wording | Original palette | Corrected | Corrected projection has expected sign |
|---|---:|---:|---:|
| *voit* versus *ne voit pas* | 51 | 53 | 56 |
| *voit* versus *rate* | 49 | 51 | 56 |
| *ne rate pas* versus *rate* | 49 | 51 | 5 |

On reversed negation, the corrected English and Mandarin results were 55/56 and 53/56 strict pairs. The **predicate coordinate flipped sign on every pair in all three languages**, and each following coordinate retained its sign on all pairs. In French the combined projection averaged −0.019. French had one tied answer in the reversed wording. Choice-order scoring would report 52 pairs. Small numerical differences occurred even in the unchanged English and Mandarin projections. The [raw-logit and vocabulary checks](../scripts/audit_polarity_pair.py) use strict margins.

The [CNRTL entry for *rater*](https://www.cnrtl.fr/definition/rater) includes several senses of failing or missing. Visual access needs a fluent reader's judgment in this context. The new [French form](review/fr.csv) separates answers and review comments from the scoring key. It includes the corrected vocabulary, polarity wording, pictured boxes and witness questions. No fluent-speaker approval has been collected.

## Can an edit switch which person saw the move?

In the 15T Apertus model, **only English passed both two-witness behavioral screens**. We tested four additional ways of asking the question on the same 96 development histories. The first screen exchanges the two names under fixed predicate order. The second changes one person's access at a time under all four assignments. Counts below require both answers in a changed pair to be strictly correct. A and B label the two witnesses.

| English question | Swap A /192 | Swap B /192 | One change A /384 | One change B /384 |
|---|---:|---:|---:|---:|
| According to X, archived | 140 | 137 | 299 | 297 |
| In X’s view | 182 | 185 | 374 | 377 |
| As far as X knows | 79 | 91 | 267 | 281 |
| From X’s point of view | 181 | 183 | 370 | 374 |
| In X’s opinion | 157 | 154 | 339 | 343 |

French *Du point de vue de X* reached 107/192 for each witness. Mandarin’s archived *在X看来* reached 80/192 and 78/192. Several Mandarin completions drew responses outside the allowed colors. These prompt comparisons reuse the same stories and do not establish a language ranking. See [archived](evidence/dec31/roles/qualification.csv), [view and knowledge](evidence/dec31/roles/role-viewpoint-15t-v1-qualification.csv) and [perspective and opinion](evidence/dec31/roles/role-literal-15t-v1-qualification.csv) counts.

We then tested an independent English donor with “In X’s view”. The assignment swap calls for **both** answers to change. Replacing one coordinate at each of ten block-7 positions achieved this in **0/335 eligible attempts and 0/384 overall**. Copying all features from the same story with the opposite assignment succeeded in 90/335, including 88 with stable controls. That comparison also used larger edits and the exact counterfactual. The [independent recount](role-donor.md) reports each witness, the effect of rebatching and all controls. The failed local intervention and absence of a second qualified language preclude a meaningful foreign test at these sites. A future test changing only one witness would instead require the other answer to stay fixed.

## What the pretraining series can establish

The [six-checkpoint comparison](part2-series.md#six-pretraining-checkpoints) includes the resumed 13.952T run. An external reader recovered access in every one of 96 pairs per comparison at block 7, even at 210B. Ordinary English–French mapped exchange passed the initial screens only at 11.852T. At 13.952T English missed the first behavioral screen, and at 15T the ordinary French mover response changed too often. No eligible check edit was common to all six ages. **These measurements do not identify when interchange emerges.**

Across both directions at 11.852T and 15T, adding a fixed vector with its sign supplied by the experimenter reproduced 759/768 of the fitted map’s observer choices. This is agreement, including wrong answers. The [shuffled fits](part2-series.md#do-the-fitted-maps-matter) ranged from zero to 187 strict wins. The data are compatible with a common space for the cue. A one-bit cue is sufficient to explain the observed agreement, so these results cannot by themselves establish a shared computation of a person’s belief.

## A fresh one-witness test with no English system message

The A100 run used Qwen2.5-14B-Instruct at decoder output 20. Each story describes markings on boxes, with new people, objects and question wording. We used one question per prompt without demonstrations or repetition. Each recipient had one preassigned donor with different names, objects, symbols and option letters. For each target, only the other two languages supplied the 64 fit pairs per language used to estimate four directions. Local and foreign donors were measured in the same coordinates. A local comparison changes the donor language back to the recipient language while keeping those directions fixed.

The first 48 changed pairs per language were for local qualification. The next 48 used different names and objects for local replication and transfer. Each half supplied 96 directed edits. Both languages must pass both local screens before a foreign direction can qualify. We required both donor versions to be correct for both donor languages and the original recipient answer to be correct on each eligible edit. Each cross-language comparison uses the same eligible edits for its local baseline. Joint success also preserves all three control choices. The fixed-vector comparison supplies the desired sign externally and compares choices on all 96 edits.

**None of the six directions qualified.** The clean model answered both versions correctly on at least 40 of 48 pairs in every language on each half. English and French missed only the requirement to keep the unrelated object's answer stable on at least 87/96 edits. Mandarin missed only the requirement to switch at least 70% of eligible answers.

| Local donor and recipient | Clean pairs /48 | Strict switches | Joint successes | Unrelated stable /96 |
|---|---:|---:|---:|---:|
| English qualification | 47 | 85/89 | 70/89 | 81 |
| English validation | 45 | 74/76 | 60/76 | 82 |
| French qualification | 40 | 60/65 | 49/65 | 76 |
| French validation | 40 | 69/74 | 58/74 | 81 |
| Mandarin qualification | 43 | 46/75 | 46/75 | 94 |
| Mandarin validation | 43 | 44/80 | 41/80 | 90 |

The following validation comparisons are diagnostic. The denominator for eligible edits differs from the local table because it requires both donors to pass. The all-attempts column counts strict counterfactual answers, including cases with a wrong initial prediction.

| Source → target | Matched local | Foreign | Foreign joint | All attempts /96 | Agreement with fixed /96 |
|---|---:|---:|---:|---:|---:|
| EN → FR | 63/68 | 64/68 | 55/68 | 88 | 95 |
| EN → ZH | 35/63 | 55/63 | 52/63 | 81 | 89 |
| FR → EN | 66/68 | 63/68 | 50/68 | 89 | 92 |
| FR → ZH | 35/63 | 51/63 | 48/63 | 77 | 85 |
| ZH → EN | 64/65 | 64/65 | 50/65 | 93 | 96 |
| ZH → FR | 60/64 | 61/64 | 52/64 | 88 | 95 |

**Mandarin showed the largest difference between donor languages.** Local edits switched 15/38 missed-to-seen and 29/42 seen-to-missed answers. English donors switched 30/30 and 25/33 respectively on their matched subset. Both transfers into Mandarin passed the foreign criteria alone. The fixed signed vector matched 552/576 foreign choices across the six directions. The same stories contribute to multiple directions. The English advantage over matched Mandarin donors was four wins in one vocabulary group and sixteen in the other. The French advantage was two and fourteen. Each group contains 24 changed pairs. The 5,000 linked history resamples condition on these word choices and one fitted set of directions. They do not measure variation across arbitrary new vocabularies. No eligible validation edit succeeded under the reversed or random controls in any foreign direction.

**Stable accuracy can hide changing answers.** On English validation the untouched object's strict score stayed at 79/96. Seven correct answers were lost and seven errors were repaired. In French the score went from 80 to 81 with seven losses and eight repairs. A post hoc split showed that when the moved object ended up in the other object's box, the English answer about the untouched object changed on 12/48 attempts, compared with 2/48 for an empty destination. In French the corresponding counts were 14/48 and 1/48. The same counts occurred with all three donor languages. This suggests testing object tracking and shared destinations separately. The breakdown leaves the original failure in place.

The independent audit verified all 32,256 intervention rows on the A100 host and again after copying them locally. Each of the 42 conditions used 96 changed histories, two directions and four questions. The same histories recur across languages and interventions. The new comparison changes the vocabulary, story, wrapper, fit and donor panel together. It cannot attribute the difference from earlier results to a single change.

[Local outcomes](evidence/dec31/holdout/local.csv) · [Transfer outcomes and uncertainty](evidence/dec31/holdout/transfer.csv) · [Every condition](evidence/dec31/holdout/arms.csv) · [Failed thresholds](evidence/dec31/holdout/failures.csv) · [Vocabulary groups](evidence/dec31/holdout/banks.csv) · [Control changes](evidence/dec31/holdout/controls.csv) · [Input hashes](evidence/dec31/holdout/status.json) · [Pooled descriptive counts only](evidence/dec31/holdout/pooled-descriptive.csv)

## Reproduction and safeguards

See the [reproduction commands](../REPRODUCING.md#december-31-audit-follow-up). The tests exercise split leakage and donor matching, strict ties against a third choice, counterfactual labels, question-dependent edits, palette versioning, tokenizer boundaries and automatic system prompts. The fresh study has a [raw recount](../scripts/audit_qwen_holdout.py), [split analysis](../scripts/qwen_holdout_split.py) and [control breakdown](../scripts/qwen_holdout_controls.py). The archived studies remain available separately. No result here authorizes a claim about onset or a multilingual mechanism for assigning observations to people.
