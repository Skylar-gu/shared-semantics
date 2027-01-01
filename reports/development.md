# Does a model have to decode what someone saw before using it?

**No separate decoding step is logically required.** A model whose answer depends on access must preserve some distinction between the two histories along a causal path to its answer. It could use the observer's name to retrieve the relevant words only when the question arrives. There need never be a stage where an English linear classifier can recover a language-independent access bit from the last story token. Conversely, an external classifier can read a redundant trace while the model uses another route or ignores access altogether.

The [collaborator’s proposal](../context/Language_Invariant_ToM_Proposal%20%281%29.pdf) asks a stronger empirical question. Across pretraining, can an English readout work in French or Mandarin before an activation from one language can selectively substitute for one in another? **That ordering remains unresolved.** We measured changes across training and within a prompt. We also verified a case in which reversing the classifier's prediction was insufficient to reverse a model answer.

## Two witnesses separate the observer from the wording

For example, the story names Maya and Leo. Leo moves the key. We append either “Maya sees this move. Sara does not see this move.” or “Sara sees this move. Maya does not see this move.” We also reverse the order of the sentences. The observer of interest is always the nonmover in the opening sentence. The completion names that observer. Swapping names preserves the words within each pair.

A classifier fitted on one-witness English stories and applied unchanged to this control scored **192/384 in all six cells**, with zero pairs in which it got both cases right. Its perfect scores on the simpler wording could reflect the single observation cue. We next fitted fresh English classifiers on the two-witness format using people disjoint from evaluation. Each column uses the same zero-based decoder block 15. The first two columns measure the observer’s access. The third is the model's own choice between two colors for the observer's believed location.

| Pretraining tokens | Language | Access at story end | Access after observer prompt | Model belief answer | Both answers right in both orders /96 |
|---|---|---:|---:|---:|---:|
| 210B | English | 384 | 384 | 209 | 2 |
| 210B | French | 331 | 384 | 208 | 0 |
| 210B | Mandarin | 208 | 359 | 210 | 0 |
| 15T | English | 384 | 384 | 330 | 61 |
| 15T | French | 382 | 236 | 291 | 39 |
| 15T | Mandarin | 293 | 276 | 285 | 25 |

The first three counts use 384 prompts each, generated from 96 histories × two access assignments × two sentence orders. The last column requires all four correct. See [counts including direct belief probes](evidence/development/scores.csv), [individual predictions](evidence/development/witness-predictions.parquet) and [paired differences](evidence/development/witness-differences.csv).

- **Within a prompt**, at 210B the English-trained Mandarin access readout improved from 54.2% to 93.5% after the prompt named the observer. The difference was +39.3 percentage points with a paired 95% bootstrap interval of +35.9 to +42.4. At 15T, the corresponding change was −4.4 points. The query also adds tokens, repeats a name and starts answer preparation. We cannot isolate which matters here.
- **Across pretraining**, the Mandarin story-end readout gained 22.1 points, while the post-question readout lost 21.6 points and model answers gained 19.5 points. In French the post-question readout lost 38.5 points while answers gained 21.6. A single position and decoder do not provide a reliable ordering of capabilities.
- The English-fit readout at each position and checkpoint is independent. A change can reflect alignment with English, local coding, or signal strength. The two-witness task adds a distractor and extra text. It permits a strategy based on matching names. Bootstraps resample 96 histories with all repeated conditions together, using 5,000 draws. Intervals describe this development panel conditional on fit, prompts and checkpoint. They do not address variation across training runs or multiple comparisons.

## One witness and the original question

We compared [210B](https://huggingface.co/swiss-ai/Apertus-8B-2509/tree/4d1413654b70c14a00c6c3179fc227b5d155ce9e) and [15T](https://huggingface.co/swiss-ai/Apertus-8B-2509/tree/96982d7c559fab9c2b19b6934ad28499c5c341e9) from the same Apertus 8B pretraining series. Each checkpoint saw the same tokenized stories. We separately screened [BLOOM 7B1](https://huggingface.co/bigscience/bloom-7b1) as another model family. See [revision inventory](developmental-candidates.md). Each model contributed 1,344 story representations and 5,184 scored completions. The language model weights stayed frozen. The [probe protocol](proposal-probes.md) describes the English fit, held-out identities, alternative phrasing and controls.

The pre-question access readout at block 15 reached 192/192 for all three languages at both Apertus checkpoints on both wordings. English-fit token count alone scored 50% in French and Mandarin on the explicit wording. A single observation phrase still permits shortcuts. Counts below use 192 stories per language, including model errors. Observer pairs require both access states right.

| Tokens | Language | Direct belief readout | External rule | Model observer | Model physical | Observer pairs /96 |
|---|---|---:|---:|---:|---:|---:|
| 210B | English | 187 | 192 | 130 | 124 | 34 |
| 210B | French | 103 | 96 | 123 | 131 | 27 |
| 210B | Mandarin | 99 | 105 | 99 | 101 | 3 |
| 15T | English | 180 | 190 | 190 | 192 | 94 |
| 15T | French | 99 | 122 | 179 | 192 | 83 |
| 15T | Mandarin | 99 | 117 | 185 | 148 | 89 |

The external rule predicts the destination when it predicts the observer saw the move and the other box otherwise. Both inputs come from probes. With exactly two boxes and one move, the correct answer is a parity function of these two bits. No single line separates the four corners perfectly. At 15T the external rule improved over a linear belief readout by 12.0 points in French and 9.4 points in Mandarin. The rule is supplied by us. Its success cannot establish that the model computed it. Because access was decoded perfectly at block 15, the external rule's accuracy there equals destination accuracy.

![Layer profiles within two Apertus checkpoints](evidence/development/depth.png)

The horizontal axis measures decoder depth. The columns differ in training age. See [all blocks](evidence/development/readout.csv), [all probe baselines](evidence/development/all-probes.parquet), [paired effects](evidence/development/effects.csv), [after-question scores](evidence/development/after.csv) and [all behavior conditions](evidence/development/behavior.csv).

Behavior uses forced choice between the first tokens of red and white continuations. The predeclared screen requires at least 154/192 observer and physical answers and 72/96 observer pairs. Only English and French qualified on the explicit wording at 15T. French paraphrases gave 52/96 pairs. Mandarin paraphrases met the numerical screen but the physical prompt put 88.8% mean probability outside the choices and had zero unrestricted top-token hits. Even the explicit Mandarin physical prompt had 88.1% outside mass. We did not combine different wordings to claim a common qualifying condition. BLOOM reached 66, 0 and 2 explicit observer pairs respectively and failed all screens. A simpler story, a different output format and different weights all distinguish these tests from the original Qwen pilots.

## Reversing the decoded answer

At 15T we replaced the scalar along the English linear access classifier's unit weight vector at the final story punctuation, output block 15. The donor came from another story in the same language with different names, objects and box colors. We tested the opposite visibility value, a same-value replacement from a different story, and an equal-length perturbation in a random orthogonal direction. All three questions received the same intervention. Eligibility requires both clean observer answers right for the recipient history.

| Recipient | Opposite-value observer flips | Same-value flips | Random flips | Mover preserved | Physical preserved |
|---|---:|---:|---:|---:|---:|
| English | 0/190 | 0/190 | 0/190 | 190/192 | 192/192 |
| French | 1/164 | 0/164 | 1/164 | 187/192 | 192/192 |

A [separate replay](evidence/development/projection-audit.csv) verified that the scalar changed the probe's classification in the intended direction in **1,152/1,152** cases, including all queries, and exactly reproduced both answer logits. The only apparent French success went from a +0.125 margin to an exact tie. The random control produced the same tie on the same row. No eligible answer switched to a strict preference for the counterfactual. This concerns a specific scalar and position. The model may use other positions, redundant features or a distributed code. A scalar edit can also put a hidden state outside the distribution of natural stories.

The intervention batch clean run differed from the original screen on one observer answer in each language, both near ties, plus 11 mover answers. We used the matched clean batch for all comparisons. See [batch differences](evidence/development/batch-differences.csv), [directional counts](evidence/development/within.csv) and [observer margins](evidence/development/exchange-details.csv).

## Decision

The early checkpoint lacks behavioral competence. The later checkpoint lacks a selective same-language edit at the probed position. We therefore withheld cross-language exchange for this study. A defensible next step is to localize an intervention on the observation clause using fresh fit stories, then verify both flip directions, same-value donors, control preservation and new wording within each language. Only a working within-language method supports the matched donor-language contrast. Intermediate [pretraining checkpoints](developmental-candidates.md) could then narrow the first observed pass of each criterion, allowing either ordering, ties, reversals or insufficient evidence.

These are exploratory results on synthetic development stories. Independent language review and locked testing remain outstanding. [Reproduction commands](../REPRODUCING.md#developmental-and-intervention-follow-ups) and [the separate Qwen and NeMo follow-ups](iteration.md) document what was run.
