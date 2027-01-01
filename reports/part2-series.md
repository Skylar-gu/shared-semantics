# Shared Semantics, Shared Computation? — December 30th, Part 2

## Developmental experiments · December 31

These are development results. No locked or out-of-distribution examples were scored. A **strict switch** requires that the new answer score higher than the original. A tie fails. **Joint** success requires that switch and unchanged predictions on every designated control. A stable control can still be wrong.

## Which prompt was used?

[View the exact user messages in all six languages and the separate Apertus completions.](evidence/dec31/prompt-examples.md)

**Regular questions are the primary comparison here.** Neither of the new intervention runs uses examples or a repeated question. The Qwen experiment uses the original explicit one-move story and a single coded multiple-choice question. Apertus completes one sentence directly without a chat wrapper. Each query is a separate forward pass on the same story. For example, the regular mover completion starts with “Thomas thinks the key is in the” or “Thomas pense que la clé est dans la boîte”. A separate control adds “who moved the key” or “qui a déplacé la clé”. The observer prompt never received that reminder.

The [earlier Qwen ICL comparison](monolingual-prompts.md) used two fully answered monolingual examples before the target, matching the question type. Each ended in an option-letter instruction, and the demonstration answer was just its code. On seed 74, the original question scored 172/330 language–history pairs, the localized instruction alone 174/330, missed then seen 191/330, and seen then missed 195/330. [Repeating the question without examples](placement.md) scored 190/330. Those six-language scores use 55 changed histories in each language. They are separate from the seed-31 steering results below. The present interventions use regular one-question prompts. A separate two-move replay in the workspace varies demonstrations and repetition. Its histories and answer format differ from this table.

## What was shared on Qwen?

**Historical prompt caveat.** Qwen's default chat template supplied an English system message. The seed-31 French palette also split *bleu marine* at the space. The corrected palette changes 424/448 French prompts and leaves the English and Mandarin texts and all answer codes intact. Values in this section reproduce the original version. [Audit and corrections](audit-fixes.md)

The [original table](part2-pilot.md) used Qwen2.5-14B-Instruct at decoder output 20. Each of four aligned positions had a common direction estimated from three fitted language directions. For a particular trial, let Δ be the calibrated local donor contrast and P the projection onto the four common directions. The rescaled edit was

$$
PΔ \;\frac{\lVert Δ\rVert_2}{\lVert PΔ\rVert_2}.
$$

The length matched the **entire local edit on that trial**. This retained its projected sign and relative amplitudes across positions. The French noun spans two tokens and shares its coefficient equally with a factor of 1/√2. The audited strict scores were 106/106 English, 96/97 French and 88/103 Mandarin. Equal length controlled for shrinkage from projection.

### One fixed vector and one donor state

We averaged the raw seen-minus-missed coordinates over 64 fit pairs per language. The resulting four numbers were 38.164, 28.496, 21.970 and 29.284. We added that vector for missed-to-seen and subtracted it for the reverse. The norm stayed at 60.073 in every language. **This test supplies the desired sign.** A second intervention copied four coordinates from a single different episode, replacing the recipient coordinates at unit gain. It needed no supplied sign in the edit equation. We chose the donor's access condition in advance. No map was fitted for this transfer.

| Recipient | Original rescaled | New fixed vector | Local single donor | Fixed vector with controls preserved | Random direction |
|---|---:|---:|---:|---:|---:|
| English | 106/106 | 106/106 | 106/106 | 98/106 | 0/106 |
| French | 96/97 | 96/97 | 96/97 | 91/97 | 0/97 |
| Mandarin | 88/103 | 102/103 | 102/103 | 94/103 | 0/103 |

All columns use the original local eligibility rule. The new intervention changes both the coefficient source and the scale. The difference in Mandarin cannot be attributed to one of these changes alone. The fixed vector preserved mover and physical answers in all 112 trials per language. It preserved unrelated answers in 102, 106 and 104 respectively.

### Does the donor language matter?

Each direction used the identical recipient prompt and the same donor episode rendered in both languages. We required the original recipient and both donor variants in **both** languages to be correct. These denominators differ from those in the single-language table. Every row covers 56 histories, two directions of change per history and 28 reciprocal donor pairs before eligibility filtering.

| Donor → recipient | Local donor | Translated donor | Translated donor with controls preserved |
|---|---:|---:|---:|
| English → French | 96/97 | 96/97 | 91/97 |
| French → English | 100/100 | 100/100 | 95/100 |
| English → Mandarin | 98/99 | 98/99 | 92/99 |
| Mandarin → English | 100/100 | 100/100 | 94/100 |
| French → Mandarin | 92/93 | 92/93 | 87/93 |
| Mandarin → French | 90/91 | 90/91 | 85/91 |

The six directions produced 576 strict wins and 544 joint wins in 580 eligible edits. These are repeated measurements on the same histories. All 672 cross-language observer predictions, including excluded cases, matched the fixed vector. Same-value donors preserved all 672 observer predictions. In 5,000 cluster resamples the paired differences were always zero. With zero observed discordance and only 28 clusters, that degenerate interval offers little information about unseen histories.

The four shared coordinates appear sufficient to transmit a binary visibility cue on this panel. Every absolute replacement had cosine at least 0.9857 with the appropriately signed fixed vector. A fit-derived threshold separated all 336 development prefixes by visibility in a post hoc check. The single-witness stories permit that shortcut. They cannot establish that the transferred state identifies **which person** observed a particular event.

The paired-contrast diagnostic instead adds the difference between two donor states. It scored 566/580. All ten extra misses came from Mandarin → English, 90/100 versus 100/100 locally. The paired gap was 10 percentage points with a 95% bootstrap interval of 5.2–14.7 points. This dependence on the intervention matters for interpretation.

[Independent raw-logit audit](evidence/dec31/qwen-audit.csv) · [Unmatched counts](evidence/dec31/qwen-summary.csv) · [Paired gaps](evidence/dec31/qwen-gaps.csv)

## Apertus qualification

The [earlier pilot](part2-pilot.md) established a one-witness English positive control at 15T. French achieved 80/82 strict switches on its check split but had preserved only 86/96 mover predictions on selection. The minimum was 87, and both splits had to pass. Its 88/96 check stability did not reverse that decision.

We fixed decoder output 7, one direction per final observation token and unit gain across ages. Each fit used 96 histories, separately per language and age. We introduced 96 new red/white histories and a second 96 with different people and black/yellow boxes. For each panel, 96 unique blue/green donor histories used different objects and people. English and French donors were translations. Each world kept the same donor across checkpoints. The original runner scheduled foreign donors using a mover reminder. It also logged the ordinary mover question. Following the request to prioritize regular prompts, we reanalyzed all stored logits using that question. Where both ordinary local screens passed but the reminder had prevented transfer, we ran the missing translated donors separately on the same fit, prompts and batches. This ordering was decided after seeing the local screens. The reminder remains a sensitivity analysis.

The primary mask requires a strictly correct recipient and both donor variants strictly correct in both languages. Clean behavior must clear 80% observer and physical accuracy and 75% both-correct pairs. The exploratory intervention screen requires 70% strict switches, wins in both directions, 90% stability separately on mover and physical questions, and 90% observer stability with a same-value donor. It also requires a 30-point lead over random and reversed edits and a positive paired bootstrap lower bound. We compare native exchange using one English basis with centered orthogonal transfer between locally fitted bases. Each method requires its own successful local interventions. A changed color vocabulary still leaves randomized answer codes, independent language review and person binding open.

### Regular one-question results at 15T

The unmodified mover question uses the same belief stem as the observer. The following table rescored every saved block-7 edit on the new black/yellow histories using this ordinary question. Thresholds remain fixed. Clean mover accuracy was 184/192 in English and 161/192 in French. Each local screen needs at least **173/192** stable mover answers. All physical answers were stable.

| Donor → recipient | Basis | Strict switches | Joint successes | Regular mover stable |
|---|---|---:|---:|---:|
| English → English | English | 176/187 | 168/187 | 181/192 |
| French → French | French | 160/178 | 136/178 | 167/192 |
| French → French | English | 146/178 | 127/178 | 171/192 |
| English → French | English | 151/178 | 132/178 | 172/192 |
| French → English | English | 176/187 | 169/187 | 182/192 |
| English → French | Mapped | 156/178 | 134/178 | 168/192 |
| French → English | Mapped | 177/187 | 170/187 | 183/192 |

**Only English passed the regular local screen at this block.** The transfer rows ran under the separately specified mover-reminder gate. They are exploratory under the regular question, even for French → English. French local mover accuracy increased from 161 to 167 correct, yet 25 choices changed. Stability measures whether an intervention affected an unrelated answer even if it corrected an error.

[Regular behavior](evidence/dec31/regular-behavior.csv) · [All regular arms](evidence/dec31/regular-arms.csv) · [Regular qualification](evidence/dec31/regular-qualification.csv)

### Other blocks and response formats at 15T

In a separate [local search at blocks 5–9](evidence/dec31/regular-depth.csv), the ordinary question was the only mover prompt in the batch. The changed batch composition shifted some BF16 margins and eligibility. English cleared the initial switch and stability cutoffs at blocks 6–9. French at blocks 6 and 7 achieved 143 and 146 strict switches out of 176 eligible edits, but only 168/192 mover predictions stayed fixed at either block. Blocks 8 and 9 preserved 174/192 mover predictions each, but switched only 112 and 95 out of 176. No block cleared both languages, so there was no winner to confirm.

We also [tested answer codes](evidence/dec31/letter-codes.csv) without examples or question repetition. With randomized color-to-letter mappings, both visibility variants were correct on 31/96 English and 45/96 French histories. With lettered boxes directly in the story, scores were 68/96 and 47/96. All fell short of 72/96. Generalization to recipient-specific codes is unresolved.

### Ordinary questions at 11.852T

At this checkpoint both languages passed the ordinary local point screen on both panels, permitting new translated-donor tests. Selection used red/white boxes and the check used black/yellow. A native edit uses the English basis directly. A mapped edit transforms the donor coordinates to the recipient's fitted basis. Each local comparison uses the same recipients and eligible edits as its translated arm. All mover stability denominators are 192, including edits excluded from switch accuracy.

| Panel | Basis and direction | Local switches | Translated switches | Ties | Joint | Mover stable | Upper gap |
|---|---|---:|---:|---:|---:|---:|---:|
| Selection | Native EN → FR | 151/179 | 158/179 | 7 | 150/179 | 184 | −1.6 pp |
| Selection | Native FR → EN | 186/189 | 182/189 | 6 | 162/189 | **172** | 3.8 pp |
| Selection | Mapped EN → FR | 166/179 | 165/179 | 1 | 156/179 | 183 | 1.7 pp |
| Selection | Mapped FR → EN | 186/189 | 187/189 | 2 | 169/189 | 174 | 0.0 pp |
| Check | Native EN → FR | 127/174 | 132/174 | 6 | 122/174 | 182 | −1.1 pp |
| Check | Native FR → EN | 189/192 | 188/192 | 2 | 177/192 | 181 | 1.6 pp |
| Check | Mapped EN → FR | 145/174 | 138/174 | 8 | 123/174 | 177 | 6.5 pp |
| Check | Mapped FR → EN | 189/192 | 191/192 | 0 | 176/192 | 177 | 0.0 pp |

**Mapped exchange cleared the initial screen in both directions.** Native French → English missed the mover threshold by one on selection. Even mapped exchange remains provisional. On selection, English local mover stability was 174/192 with a lower confidence limit of 85.9%. On check, French baseline pairs were 78/96 with a lower limit of 72.9%. These are below the respective 90% and 75% requirements for a developmental claim. The [supplemental audit](../scripts/audit_regular_transfer.py) independently verified all 32 added files, including fitted coordinate transformations, eligibility, ties, stable answers and joint successes.

### Sensitivity to an explicit mover reminder at 15T

**With the reminder, both directions passed the exploratory screen on both panels.** The black/yellow check also cleared the individual interval requirements. Before intervention, English answered both observation variants correctly on 92/96 histories and French on 84/96. Both languages scored 192/192 on physical location and the explicit mover question. Of 96 linked donor histories, 95 had both variants strictly correct in both languages. These left 187 eligible English recipients and 178 French recipients. All 192 interventions per recipient language remain in the control denominators.

| Basis and donor → recipient | Local donor | Translated donor | 95% interval for translated success | Local minus translated | One-sided 95% upper gap |
|---|---:|---:|---:|---:|---:|
| English basis, English → French | 146/178 | 151/178 | 79.5–89.8% | −2.8 pp | −0.6 pp |
| English basis, French → English | 176/187 | 176/187 | 90.5–97.3% | 0.0 pp | 1.1 pp |
| Mapped, English → French | 160/178 | 156/178 | 82.6–92.3% | 2.2 pp | 4.0 pp |
| Mapped, French → English | 176/187 | 177/187 | 91.3–97.8% | −0.5 pp | 0.0 pp |

The native English → French result includes 83/83 missed-to-seen and 68/95 seen-to-missed trials, with seven ties across the two directions. In reverse it was 88/93 and 88/94 with zero ties. All strict wins in this table also preserved both primary controls. Same-value transfer kept the observer answer on 188–191 of 192 edits. The strongest reversed or matched random control produced at most three strict wins in any check comparison. We used 5,000 linked resamples of the 96 recipient and donor histories. All four upper bounds cleared the 10 percentage point margin. Estimates are conditional on this fitted intervention and this question format.

Two limitations affect qualification.

* **The mover reminder changes the result.** On the check panel the French local basis preserved the original mover answer only 167/192 times. Even English → French native transfer scored 172/192, one below 173. With the reminder, each scored 192/192. A model can recover the mover using that additional wording. We cannot conclude that the intervention leaves the original French mover computation intact.
* **Selection was less certain.** French paired behavior was 79/96 on red/white, above the 75% point gate, with a 95% lower limit of 74.0%. The check scored 84/96, with an 80.2% lower limit. The earlier point screen remains separate from an onset claim requiring simultaneous evidence across ages.

The same requested coordinates were supplied across all questions. BF16 recomputation of the prefix can vary slightly across batches. An independent audit verified all 60 summary rows, 64 raw prediction files, donor assignments, centered maps and intervention intervals at 15T. Applying a single donor gave strong evidence of compatibility for an explicit binary cue. Reliance, binding, generalization to arbitrary codes and shared downstream reasoning require separate tests.

[Clean behavior](evidence/dec31/simple-behavior.csv) · [Local and translated arms](evidence/dec31/simple-arms.csv) · [Intervals](evidence/dec31/simple-intervals.csv) · [Transfer screens](evidence/dec31/simple-transport.csv) · [Matched-site readouts](evidence/dec31/simple-readouts.csv)

### Six pretraining checkpoints

The same 96 changed histories per panel were replayed at each age. The access readout at block 7 got 96/96 pairs in each of 48 source × target × panel × age comparisons. The behavioral results below count both answers strictly right. They concern one witness and one move. Confidence requirements are separate from the initial screens.

| Tokens | EN selection | FR selection | EN check | FR check | Ordinary bilingual screen |
|---|---:|---:|---:|---:|---|
| 210B | 24 | 24 | 10 | 35 | Baseline below threshold |
| 4.200T | 69 | 29 | 58 | 60 | Baseline below threshold |
| 10.172T | 45 | 84 | 69 | 86 | English baseline below threshold |
| 11.852T | 95 | 85 | 96 | 78 | Mapped transfer passed point screens only |
| 13.952T | 66 | 81 | 82 | 84 | English selection below threshold |
| 15.000T | 95 | 79 | 92 | 84 | French local mover stability too low |

There were zero common eligible check edits across all six ages in either recipient language. At 13.952T the English check result exceeded the cutoff after selection fell short. We kept both results. No measurement establishes the relative onset of readout and interchange. The two-witness task still lacks qualified local interventions in both languages, so we stopped before expanding to ten ages or evaluating locked examples.

### Do the fitted maps matter?

The [post-audit controls](evidence/dec31/apertus-map-controls.csv) used the same block, check histories, ordinary questions and masks. The fixed edit added or subtracted the mean seen-minus-missed vector from the recipient's independent map histories. We supplied the sign. Each shuffled map permuted target histories and inverted the access correspondence for exactly half of them before fitting. We repeated this with seeds 31, 32 and 33. Every original mapped logit and requested and realized projection replayed exactly.

| Age and direction | Eligible | Mapped wins | Fixed wins | Shuffled wins by seed | Fixed and mapped answers match /192 |
|---|---:|---:|---:|---|---:|
| 11.852T EN → FR | 174 | 138 | 145 | 134, 119, 75 | 185 |
| 11.852T FR → EN | 192 | 191 | 190 | 187, 0, 177 | 191 |
| 15T EN → FR | 178 | 156 | 158 | 0, 143, 34 | 191 |
| 15T FR → EN | 187 | 177 | 177 | 165, 140, 83 | 192 |

In **759/768** directed edits, including ineligible cases, the fixed vector produced the same observer answer as the fitted map. The model accepts a binary cue supplied at these positions. Success with a sign supplied by the experimenter leaves the source of that sign unresolved. Large differences across the three shuffled fits show why one arbitrary shuffled map is an inadequate baseline. We did not use these controls to select a map, gain or age.

## Two witnesses with independently varied access

At 15T we scored 13,824 new single-question completions without demonstrations. All stories introduced both witnesses and the mover. We compared the ordinary belief stem with a viewpoint stem such as “According to Sarah, the key is in the”. A name swap exchanges the two witnesses while fixing positive and negative clause order. The independent manipulation changes one witness's access while holding the other fixed. Each cell below shows both-correct pairs for witness A and witness B separately, over 96 histories.

| Language | Wording | Name swap, A and B /192 each | Independent flip, A and B /384 each |
|---|---|---:|---:|
| English | Belief | 86 and 86 | 150 and 152 |
| French | Belief | 83 and 77 | 156 and 150 |
| Mandarin | Belief | 54 and 52 | 66 and 61 |
| English | Viewpoint | 140 and 137 | 299 and 297 |
| French | Viewpoint | 57 and 53 | 153 and 145 |
| Mandarin | Viewpoint | 80 and 78 | 156 and 158 |

Only English viewpoint with independent flips cleared the behavioral point screen. English viewpoint on the name swap fell short of 144 pairs for both witnesses. The Mandarin physical question explicitly asked for the box color. It scored 571/768 across the factorial conditions and still had high outside probability. No language pair cleared the two-witness gates for exchange.

[Qualification and format diagnostics](evidence/dec31/roles/qualification.csv) · [Clause order](evidence/dec31/roles/by-contrast.csv) · [Direction](evidence/dec31/roles/by-direction.csv) · [Confusions](evidence/dec31/roles/confusion.csv)

### Editing one designated witness in English at 15T

We assigned one witness per history and edited the four positions ending that person's observation clause at block 7. A donor from a separate one-witness story supplied the cue. We chose the recipient's clause, so the donor did not need to specify which person had seen the move. Across 96 histories, two clause orders and two values of the other person's access, there were 384 changed pairs or 768 directed edits.

Clean performance for the assigned witness moved from 295/384 pairs to 301/384 in the intervention batches. [Rebatching](evidence/dec31/roles/clean-link.json) changed 45/3,072 choices and 47 strict correctness indicators. All causal comparisons use the new matched batches.

The intervention switched **496/685** eligible answers (72.4%, 95% interval 67.9–76.5%), with 44 ties. Of these, 435 also preserved all controls. The other witness stayed fixed in 694/768 cases (90.4%, lower limit 88.3%), the mover in 755/768, and reality in 768/768. Same-value replacement preserved 759/768 target answers. Random and reverse edits produced 2 and 3 wins out of 685. Both the switch and other-witness stability intervals cross the thresholds.

Clause order matters. When we edited the first clause, the target switched 276/346 times, yet only 331/384 other-witness answers remained stable. Editing the last clause yielded 220/339 switches and preserved 363/384 other-witness answers. Neither order cleared both point thresholds separately. The pooled result is too fragile to establish role-specific exchange.

[Arm counts](evidence/dec31/roles/summary.csv) · [Role and order breakdown](evidence/dec31/roles/by-role.csv) · [Intervals](evidence/dec31/roles/status.json)

## Depth, training and the position of the question

This comparison uses the original two-witness, two-object task. The first nonmover in the opening defines witness A. We fit ridge classifiers on 96 histories and score 96 disjoint localization histories in each language. Each history has two clause orders and two assignments. Paired accuracy counts both assignments correct within each order, giving 192 changed pairs per language. The fit and evaluation rows are held fixed across positions. Pooled fits on both witness questions are reported separately.

At each age we measured all 32 decoder outputs at five sites, with zero spill beyond their semantic endpoints in the tokenizer. The original 15T behavioral margins replicated exactly. Of 1,050 earlier readout counts, 1,045 matched exactly. Five differed by a single prediction, including three shuffled baselines and two overlapping block-31 English belief counts. The new calculation uses a float32 Gram matrix and a float64 solve. The earlier reference used double precision throughout.

![Block and checkpoint comparison](evidence/dec31/depth-training.png)

![Position comparison](evidence/dec31/positions.png)

Across the six ages in the table above, the block-15 English → French story-end access readout scored 74, 76, 162, 115, 151 and 163 of 192 changed pairs. The corresponding belief readout scored 3, 5, 23, 14, 29 and 5. The drop at 11.852T cautions against assuming a smooth training trajectory.

At 15T the English-trained access decoder at block 15 got both assignments right in **163/192** French story-end pairs. The reverse scored **45/192**. Locally trained readouts scored 184/192 in English and 185/192 in French. After the queried name, every language direction scored 192/192 on the first witness. Even the separate pooled readout scored 384/384 for all nine directions there. By the last token, the A-only fit scored 137/192 English → French and 129/192 in reverse. The name may help retrieve the cue. A matched neutral continuation and a non-question name repetition remain necessary to isolate the cause. The last-token decline alone has no favorable or unfavorable interpretation.

Belief and access give different results. At 15T, block 15, English → French, only 5/192 story-end pairs and 17/192 last-token pairs were fully correct for the believed location. A decoder can recover the observation flag while missing which physical location it implies. The two-witness behavioral gate remains separate from both measurements.

The readout bands use 5,000 linked whole-history draws and the maximum deviation over blocks and sampled ages separately for each direction, label and site. For the surface comparison each draw reselects the strongest of constant, character length, token length, character counts and word counts. The nominal descriptive screen requires 80% balanced accuracy, 75% paired accuracy in each order and a positive lower bound over these baselines. We also shift both numerical cutoffs by five points. Consecutive screens in the windows file are descriptive. They cannot establish training order without qualified causal comparisons at the same sites. Position differences use pointwise paired intervals.

[Strict model behavior](evidence/dec31/behavior.csv) · [Block 15](evidence/dec31/block15.csv) · [All curves](evidence/dec31/curves.csv) · [Two-question fits](evidence/dec31/pooled.csv) · [Position differences](evidence/dec31/position-changes.csv) · [Consecutive screens](evidence/dec31/readout-windows.csv)
