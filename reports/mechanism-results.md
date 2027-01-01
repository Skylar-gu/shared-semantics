# Where does the visibility edit stop working?

Qwen2.5-14B-Instruct · 30 December 2026 · Development and pilot diagnostics

**The block-20 edit can change the observer’s answer while leaving it tied to the old destination.** In English, when the observer should switch from missing a move to seeing a new destination, the joint edit retrieved the old destination in 15/24 cases and the new one in 6/24. Even the destination-only positive control often failed on physical facts. This limits what the joint failure tells us about binding.

## One move, two edits

The [factorial design](factorial-design.md) used 24 development histories per language and both initial observation states. V uses a different world’s visibility contrast. D uses the same world’s own alternate-destination prefix at the original visibility. Joint adds both. These are exploratory within-language tests on reused development material.

| Criterion | English | French | Mandarin |
|---|---:|---:|---:|
| V correct, changed observer /48 | 47 | 47 | 33 |
| V correct, eligible observer | 41/42 | 43/44 | 31/44 |
| D correct, changed observer /24 | 2 | 7 | 11 |
| D correct, physical /48 | 17 | 21 | 31 |
| D correct, mover /48 | 3 | 18 | 27 |
| Joint correct, missed → seen observer /24 | 6 | 11 | 10 |
| Joint correct, seen → missed observer /24 | 20 | 21 | 18 |
| Joint correct, all changed questions /144 | 50 | 66 | 88 |
| Joint-norm noise correct on same /144 | 2 | 1 | 1 |
| Joint unrelated prediction preserved /48 | 41 | 36 | 25 |
| All three joint changes correct and unrelated preserved /48 | 4 | 9 | 11 |

V eligibility requires a correct clean observer answer and both donor answers correct. D changes 120 questions and leaves 72 unchanged. It preserved 57, 57 and 47 of those 72 predictions respectively. Its physical and mover text counterfactuals were correct on all 48 each in every language. Joint missed → seen must retrieve a new destination. Seen → missed can succeed by retrieving the starting box regardless of D.

For the observer, adding D changed the answer **only on the visible branch** in 10, 19 and 19 of 48 directional comparisons. Requiring all four answers correct across zero, V, D and joint leaves **5, 13 and 9**. The equivalent four text prompts were all correct in **20, 21 and 21 of 24** distinct histories. The text grid repeats in both directions. Requiring all four questions correct in every activation condition leaves 0, 6 and 3 of 48. No language passed the 90% joint unrelated-preservation criterion.

## Two moves, one observed

On [opposite observation schedules](relational-design.md), each event’s question has 48 changed pairs. Both observation flags toggle together. One English-trained decoder per label and site was tested on explicit monolingual prompts. The binary labels are balanced.

| Readout or model answer | English | French | Mandarin |
|---|---:|---:|---:|
| Final event seen, block 20 event end /192 | 192 | 192 | 192 |
| Which object was seen, same site /192 | 138 | 112 | 104 |
| Queried event seen, block 44 final token /192 | 191 | 121 | 172 |
| Queried event seen, both correct /96 | 95 | 25 | 76 |
| Actual belief answer, both correct /96 | 44 | 18 | 29 |

Each pre-question vector serves both questions, so the first two rows repeat 96 distinct prefixes. Length and position alone recover English final visibility perfectly. Character and word counts each scored 50% for the object seen. With same-language fits at block 44, queried visibility reached 99.5%, 99.0% and 99.5%, and random 16-dimensional projections reached 80.7%, 78.6% and 87.5%. A late readout can recover information that the model fails to use consistently. These results establish neither when the belief is computed nor how the answer is retrieved.

## Repeated moves and a stale display

On [48 three-event development histories](oracle-design.md), changing visibility of the first target move changes the answer only when the second target move was missed. The observer got both variants right on **12, 2 and 2 of 96** such pairs. Changing visibility of the second target move yielded **94, 40 and 57 of 192** pairs. Matched display questions yielded **21, 23 and 34 of 96** early pairs and **107, 107 and 127 of 192** late pairs. No condition met 75% for either changed-pair test. The display makes its update rule explicit.

When the latest target move was missed, the observer chose the last observed target box versus the actual box 101 vs 23 times in English, 41 vs 125 in French and 62 vs 92 in Mandarin, each out of 192. The remaining answers picked the third box. With both target moves missed, seeing the distractor changed accuracy from 13 to 6, 1 to 2 and 3 to 0 correct out of 48. The earlier distractor effect varied across these prompts, with floor effects in two conditions. Independent speaker review remains pending.

## Kiswahili pilot repair

The strongest [wording condition](kiswahili-design.md) stayed at 62/96 changed observer pairs, below 72/96. The targeted generic direct visibility question yielded 75/96 pairs. Naming the item reduced direct pairs to 51/96 and observer pairs with *anafikiri* to 45/96. The two *anadhani* conditions yielded 39 and 36 observer pairs. These are post hoc screens on the same pilot worlds.

The short-prompt rerun changed two observer predictions from the earlier batch, yielding 17/96 pairs versus 18/96 earlier. All repair comparisons use that rerun. The repair leaves the correct answers fixed. Of 79 observer errors, the original reference was correct on 50, including 49 missed moves.

| Block-20 condition | Repairs on eligible errors /50 | All repairs /79 | New observer errors /113 | Both correct /96 | New physical errors /192 |
|---|---:|---:|---:|---:|---:|
| Identity | 0 | 0 | 0 | 17 | 0 |
| Matched original prefix | 3 | 3 | 0 | 20 | 1 |
| Random shift | 1 | 2 | 2 | 17 | 0 |
| Opposite visibility | 0 | 0 | 48 | 0 | 1 |

All three matched repairs were on missed moves. Matched minus random observer accuracy was **+1.6 percentage points** (95% interval −1.0 to +4.2, 5,000 paired bootstrap draws over 96 worlds). The matched swap also spoiled one physical answer. Noise matched the observer shift at each token and was reused on physical queries. The corresponding physical shift norms differed by up to 3.6%. This small repair does not validate the proposed mechanism.

## Decision and audit

Keep compositional transport and locked evaluation closed. First localize a destination intervention on fit worlds that reliably changes the physical and mover answers while preserving missed-observer and unrelated answers. Test it separately before recombining it with V. For Kiswahili, seek independent review and stable clean pair performance before further repair experiments.

The [read-only CPU audit](../experiments/mechanism_audit.py) reconstructed the factorial labels from initial locations and moves, checked raw logit choices, pair and repair counts, and independently solved three English binary ridge fits in float64. Their scores agreed with the saved metrics. Run `PYTHONPATH=src uv run --frozen python experiments/mechanism_audit.py` with the original `runs/mechanism`, `runs/behavior-followup` and `runs/target-kiswahili` directories present.
