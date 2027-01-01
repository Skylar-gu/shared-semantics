# Which edits change a belief answer?

This pilot follows [December 30th, Part 2](../context/coding-agent-spec-dec30-part2.md). It asks whether increasing an edit helps, how much of a successful Qwen intervention lies along directions common to three languages, and where a change of witness identity can affect an Apertus answer. All measurements use development or exploratory fit histories. The language model weights remained frozen. The main test and out-of-distribution sets stayed sealed.

**Main result.** The Apertus block-15 readout could be reversed without changing a single eligible answer to a strict counterfactual preference. A four-token edit at block 7 worked on 91/92 English trials. In Qwen, at matched strength, directions estimated using just the other two languages achieved 106/106, 94/97 and 86/103 in English, French and Mandarin. This supports a shared direction for steering, conditional on a local donor contrast.

## Scaling the Apertus readout

**No strength in the tested range succeeded.** At block 15 of Apertus 8B after 15T tokens, we estimated the scalar that an English-trained access classifier reads at the final punctuation. For every prompt we added a multiple of the difference between the donor and recipient scalar along the classifier’s unit direction. At gain 1 this replaces the scalar, while gains above 1 move beyond the donor value. Only one token and one direction were edited.

| Gain | English readout reversed /192 | French readout reversed /192 | English strict answer changes /190 | French strict answer changes /164 |
|---:|---:|---:|---:|---:|
| 0.5 | 52 | 87 | 0 | 0 |
| 1 | 192 | 192 | 0 | 0 |
| 2 | 192 | 192 | 0 | 0 |
| 4 | 192 | 192 | 0 | 0 |
| 8 | 192 | 192 | 0 | 0 |
| 16 | 192 | 192 | 0 | 0 |

The first two columns use observer questions only. Both variants of the unedited observer question had to be correct for the answer-change columns. An answer had to favor the counterfactual color strictly. A tie did not count. Removing the one French pair with a clean tie gives 0/162 strict changes. Every strength reuses the same stories. The denominator does not grow sixfold.

In both the 48-history selection and 48-history check panels, no gain qualified. Both come from the earlier development experiment. The expected effect was also absent in the continuous margin. Among eligible questions the mean logit shift toward the desired answer ranged from −0.017 to +0.007 in English and −0.044 to +0.008 in French. No gain had a positive lower bound against the matched random edit. Physical choices were stable in every positive-gain trial. Mover stability ranged from 184 to 190 of 192 in English and 186 to 188 in French. The same-value donor stress test at 16× itself reversed 406/1,152 readouts, so it cannot serve as a value-preserving control at that strength.

A second calculation reconstructed 17,280 predictions across 15 arms, including the three questions, and matched the clean and unit-gain logits to the original run. The zero result applies to this decoder, position, layer, task and scaling range. Other components could carry the information. [Strength curves](evidence/part2/gain-15t.csv) · [Paired margin differences](evidence/part2/gain-margin-vs-random.csv) · [Prompt records](evidence/part2/gain-predictions.parquet)

## An earlier Apertus site succeeds on the one-witness task

The failed scalar edit prompted a separate discovery run on the original English and French one-witness histories. We changed three aspects of the intervention. We scanned eight blocks, used four positions from the last token of the access predicate through final punctuation, and estimated one direction per position from the average seen-minus-missed activation on 96 fit histories in the same language. We replaced the four projected values with those from a separate same-language donor story with different people, objects and box colors. At unit gain only the four donor coordinates replace the local ones. The donor assignment uses the intended visibility. The edit never receives the recipient's answer label.

At unit gain, block 7 maximized strict joint wins in both languages on the 48 selection histories. The same four-token procedure at block 15 had zero strict successes in both. Gain selection at block 7 used 0.5, 1, 1.5 and 2. At 1× and 1.5× English produced 96/96 strict wins, with 92 and 89 joint successes respectively. French produced 84/84 at both strengths but changed too many mover answers. At 2× French had the most joint wins but preserved only 86/96 mover answers, one below the required 87. No French setting qualified.

![Layer and gain curves for the one-witness Apertus intervention](evidence/part2/one-clause.png)

On the other 48 histories, requiring both recipient variants correct before editing gave the following results. Strict wins require a strictly higher logit for the counterfactual color. Joint wins also preserve the mover and physical answers. Control counts use all 96 trials. The one-witness stories have no unrelated object.

| Check condition | Strict wins | Missed → seen | Seen → missed | Joint wins | Mover stable | Physical stable |
|---|---:|---:|---:|---:|---:|---:|
| English, block 7, 1× | 91/92 | 46/46 | 45/46 | 84/92 | 89/96 | 96/96 |
| French, block 7, 1× | 81/82 | 41/41 | 40/41 | 58/82 | 70/96 | 96/96 |
| French, block 7, 2× diagnostic | 80/82 | 40/41 | 40/41 | 74/82 | 88/96 | 96/96 |

The English random, reverse and same-value controls gave zero strict wins each. The same-value edit preserved all 96 observer answers. French 2× random and reversed edits produced 1 and 8 strict wins respectively. The same-value edit preserved all 96 observer answers. The French 2× check cannot override the failed selection gate.

All 16 donor pairs per language were clean-correct on both observer answers. With Part 1 eligibility (recipient correct on the original question and both donor variants correct), English achieved 91/94 and the French 2× diagnostic achieved 80/89. The two definitions answer different questions. [Donor-cluster intervals](evidence/part2/one-clause-check.csv) resample the 16 repeated donor groups, with all associated recipient questions kept together. See [all blocks and strengths](evidence/part2/one-clause.csv), [prompt predictions](evidence/part2/one-clause-predictions.parquet), [English donors](evidence/part2/one-clause-en-donors.csv) and [French donors](evidence/part2/one-clause-fr-donors.csv).

**Interpretation.** Block 7 supplies a promising English one-move intervention for further checks. Comparing this procedure across blocks shows depth sensitivity with the span and fit rule fixed. Comparing it to the original scalar edit also changes the span and the direction estimator. This experiment cannot isolate their individual contributions. The one-witness task admits a polarity shortcut. It has not yet established exchange between languages or binding to the correct witness. The same histories and prompts were previously examined in development. Independent lexical confirmation, translation review and multi-witness validation remain open.

### Does the result depend on which story donates the coordinates?

The initial donor index shared a parity bit with the recipient destination. This meant that one donor name always went with a particular recipient color. We therefore froze the settings and crossed every check story with **all 16 same-language donor episodes**, covering both donor names, four objects and both directions. The original assignment reproduced the saved logits exactly. Each other donor supplied either opposite or unchanged observation status. This balances donor name against recipient location during the check. It cannot remove a possible influence of the original pairing on selection.

| Check | English 1× | French 2× diagnostic |
|---|---:|---:|
| Eligible questions with a strict win for every donor | 91/92 | 76/82 |
| Strict wins for both flip directions for every donor, by recipient history | 45/46 | 35/41 |
| Strict win and both controls stable for every donor | 83/92 | 65/82 |
| Strict wins across eligible repeated edits | 1,463/1,472 | 1,261/1,312 |
| Mover stable on all repeated edits, including ineligible | 1,427/1,536 | 1,410/1,536 |
| Physical stable on all repeated edits | 1,536/1,536 | 1,536/1,536 |
| Observer stable with same-value donor | 1,533/1,536 | 1,536/1,536 |

Every same-value condition had zero strict switches among eligible questions. The intervals in the [per-donor table](evidence/part2/donors.csv) resample recipient histories, keeping all 16 donors together. Repeated edits are dependent. The 16 donors vary names, movement and object within one explicit wording. This check supports robustness to donor identity on that template. It does not repair the French selection failure. [All donor predictions](evidence/part2/donor-predictions.parquet)

## What is shared across the Qwen fits?

For each aligned position, we compared the English, French and Mandarin rank-one directions trained previously at Qwen2.5-14B-Instruct block 20. A literal intersection would require collinearity. None of the four positions had a nonzero common line at relative singular-value tolerance 0.000001. This is a result about the fitted directions. It does not exclude a common higher-dimensional circuit.

We estimated the unit direction maximizing average squared projection onto the three fits, weighting each language equally. The two French noun subtokens receive half weight each. The mean squared overlaps were 65.7% at the end of the observation predicate, 70.5% at the demonstrative, 64.8% at the movement noun and 80.5% at punctuation. These figures concern the orientation of the fitted vectors. They do not measure the fraction of model behavior explained.

For each original intervention, we projected its actual vector at each site onto this common direction and subtracted that projection to form the remainder. For French the aligned noun coordinate is the sum divided by √2, and the difference stays in the remainder. The two vectors are orthogonal and sum to the full edit before casting. The remainder can still contain features shared by a pair of languages. We tested each component at its natural magnitude and after restoring the full edit's total length, preserving relative token weights. The original, identity and equal-length random edits provide controls. Other-language projections leave the evaluated language out when estimating the common directions. All projections still use the local intervention to supply sign and amplitude.

### Which component changes the answer?

The table shows strict preference for the counterfactual answer among eligible one-move edits. The recipient and both donor variants had to answer correctly before intervention. There were 56 development histories, two directions per history, and 28 reciprocal donor pairs per language. The original effect uses the calibrated gain of 1 in English and French and 0.70 in Mandarin. All interventions here use a donor **in the language of the recipient**.

| Edit | English /106 | French /97 | Mandarin /103 |
|---|---:|---:|---:|
| Original | 91 | 96 | 74 |
| Common component at natural length | 106 | 94 | 68 |
| Remainder at natural length | 0 | 27 | 0 |
| Common component at full length | 106 | 96 | 88 |
| Remainder at full length | 0 | 62 | 1 |
| Equal-length random direction | 0 | 0 | 0 |
| No change | 0 | 0 | 0 |

At equal length, the common component outperformed the original intervention by **14.2 percentage points in English** and **13.6 points in Mandarin**, with identical strict outcomes in French. Paired 95% bootstrap intervals were +8.9 to +19.3 and +6.8 to +21.0 points respectively. These intervals use 5,000 resamples of the 28 donor pairs. They describe the sampled development histories conditional on one set of fitted directions. They do not measure variation across training seeds. The exact equality in French is limited to this sample.

Requiring the correct switch **and** stability of all three controls on that edit gives 96/106, 91/97 and 80/103 at full length versus 86/106, 91/97 and 68/103 originally. On all 112 edits, unrelated answers stayed fixed on 102 English, 106 French and 104 Mandarin trials. The rescaled common edit also changed two English mover answers. Every physical answer stayed fixed.

For French, the unscaled remainder only helped when changing a missed move to a seen one (27/46 versus 0/51 in reverse). At full length, it worked in both directions (41/46 and 21/51). In Mandarin the natural common projection was weaker than the full edit even though it retained about 71% of squared edit length. At equal length it gained 14 cases and lost none versus the original. This makes shrinkage an important confound when comparing subspaces.

![Component edits at natural and restored lengths](evidence/part2/components.png)

These findings support a causally useful common component on this particular observation task. Estimating the direction used all three languages' fits. The original within-language shift still carries information about the requested change. The effect could arise from an abstract access variable, a cue such as negation, or a more general intervention on response selection. Only a separate role-conditioned, cross-language donor test can distinguish those interpretations. The loss of performance after adding a remainder need not mean that component suppresses the signal in ordinary processing.

[Summary and control stability](evidence/part2/components-summary.csv) · [Geometry](evidence/part2/components-geometry.json) · [Paired effects](evidence/part2/component-effects.csv) · [Observer records](evidence/part2/component-observers.parquet)

### Estimating the common directions without the evaluation language

For each language, repeat the projection with directions estimated **only from the other two languages**. In the English column, for example, French and Mandarin determine the lines. The original English contrast determines which way and how far to move along them. The estimates remain conditional on a fitted local intervention.

| Effect | English /106 | French /97 | Mandarin /103 |
|---|---:|---:|---:|
| Other two fits, projected length | 88 | 47 | 35 |
| Other two fits, full length | 106 | 94 | 86 |
| Other two fits, full length with all controls stable | 86 | 90 | 79 |

The strength adjustment matters particularly for missed-to-seen edits. The French projected-length edit succeeded on 1/46 such cases and 46/51 in reverse. Restoring its length gave 46/46 and 48/51. In English, restoring length also changed 11 mover answers and 11 unrelated answers across 112 edits. In French and Mandarin at full length every mover and physical answer stayed fixed. The French noun alignment retains a subtoken-difference signal in the remainder. We cannot interpret that remainder as distinctly French.

An independent CPU audit reproduced the four common directions from the bases and verified all 9,408 predictions in the original seven-arm comparison. The raw counts and matched contrasts for the additional two arms were subsequently checked against the same recipients and eligible masks.

### Selecting a scale for the original language-specific edits

We expanded the original calibration range to 0.70, 0.75, 0.80, 0.85, 1.00 and 1.10. On seed 30, maximize strict target wins with all three answers preserved, subject to the behavioral, target and per-control gates. Break ties toward smaller gains. Check the choice on the seed-31 lexical panel used above. Both panels have been inspected before, so this is exploratory. The earlier component analysis keeps the original fixed scales to avoid changing two things at once.

| Language | Selected gain | Joint wins on selection | Strict wins on check | Joint wins on check |
|---|---:|---:|---:|---:|
| English | 1.10 | 91/96 | 103/106 | 97/106 |
| French | 0.70 | 94/100 | 96/97 | 91/97 |
| Mandarin | 0.70 | 65/99 | 74/103 | 68/103 |

At the chosen scales both reversed and random controls scored zero eligible hits in each language. English and French selected endpoints of the tested grid. These are the best qualifying settings we observed, with no evidence for a global optimum. Mandarin illustrates why the criterion matters. At 1.10, strict target wins rose to 92/99 during selection but only 97/112 unrelated answers stayed fixed. Even 0.75 missed the 101/112 stability requirement by one. [All scale and omitted-language measurements](evidence/part2/qwen-gain.csv)

## Two witnesses, two assignments and five questions

The 15T Apertus pilot now introduces the mover and both witnesses at the beginning. One witness sees the move and the other misses it. Exchanging the two names in the observation sentences keeps the words fixed and changes **both** witnesses’ beliefs. We also reverse the order of the positive and negative sentences. We queried each witness, the mover, the physical location and an unrelated stationary object. Trials use new synthetic fit, localization and development panels of 96 histories each with disjoint people across the panels. The two-color task is a pilot of Part 2. It does not cover the planned three-location task or the independent visibility factorial.

### Reading a person’s observation

The first nonmover in the opening sentence defines witness A. This designation is recoverable before any question. We fitted ridge classifiers on English and applied them to the localization identities. At zero-based block 15 these are the numbers correct per story, including when the model's answer was wrong.

| Readout | English | French | Mandarin |
|---|---:|---:|---:|
| A's access at story end /384 | 376 | 354 | 253 |
| A's access after the A question, same fit rows /384 | 384 | 329 | 382 |
| Queried person's access after either question, pooled fit /768 | 767 | 763 | 768 |
| Queried person's believed location after either question, pooled fit /768 | 513 | 407 | 384 |

The matched comparison holds the fit and evaluation histories and role fixed across positions. Pooling fits on both question roles doubles the number of training rows, so compare those scores separately. In Mandarin the pooled belief decoder got **zero of 384 changed pairs** right on both assignments despite perfect access readout. A repeated name can support lexical matching. The result establishes availability to these particular decoders. It does not show how the transformer derived its own answer. [Readouts at eight blocks and baseline controls](evidence/part2/readouts.csv)

### Changing the witness names in the same episode

On 24 localization histories per language we copied the residual states of the matched alternative story at the positions where witness-name tokens differed. We also tried the entire pair of observation sentences and the final story punctuation. The question and all words outside the observation sentences were identical. The last-block edit at a prefix position produced exactly the clean margins, as expected. Each language selected block 3 and the two changed token positions over the punctuation alternative. This is the earliest sampled block. The experiment cannot establish the exact depth at which the model computes a belief.

![Strict changes across decoder blocks](evidence/part2/localize.png)

On 96 development histories per language with new identities, the selected edit yielded the following results. Each witness question was eligible if the unedited model got both assignments correct for that history and sentence order. This produced 356, 278 and 330 eligible questions out of 768. These repeated measures derive from 96 histories per language. The last column requires that both witness questions be eligible and both switch strictly, with the three other answers unchanged.

| Language | Clean pairs by witness /192 each | Name swap | Random | Both switch and all controls stable |
|---|---:|---:|---:|---:|
| English | 94 and 84 | 340/356 | 40/356 | 126/152 |
| French | 68 and 71 | 258/278 | 36/278 | 92/128 |
| Mandarin | 87 and 78 | 313/330 | 40/330 | 93/118 |

The paired advantage over random was 84.3 points in English, 79.9 in French and 82.7 in Mandarin, resampling whole histories. Removing clean ties preserved the qualitative result. The answers about the stationary object stayed fixed on 370/384, 334/384 and 352/384 trials. French falls below the 90% stability criterion. Recovery of the stationary object's location was also poor before intervention. Mandarin physical questions placed 90.1% mean probability outside the choice set and had no correct unrestricted top completions, despite 321/384 correct forced choices.

**No language reached the 144/192 clean pair requirement on either witness.** Selection on clean-correct stories and copying from the exact alternative episode make this an upper-bound localization test. Early token replacement can effectively rewrite the story. It does not isolate a language-independent observation variable. Cross-language exchange on this task remains unqualified.

[Localization scan](evidence/part2/scan.csv) · [Clean behavior](evidence/part2/dev-behavior.csv) · [Control outcomes](evidence/part2/dev-edits.csv) · [Paired intervals and tie sensitivity](evidence/part2/dev-effects.csv) · [Prompt records](evidence/part2/dev-predictions.parquet)

## Reproduction and limits

[Run instructions](../REPRODUCING.md#part-2-pilot) cover all six GPU stages and the CPU analysis. [Decisions](../context/experimental-decisions.md) record the tested settings. Eligibility and control definitions differ between one-witness, two-witness and Qwen experiments. Rates should be compared within each panel. All results are from development data, one checkpoint per architecture and a limited set of synthetic language drafts. This pilot does not date emergence across pretraining.
