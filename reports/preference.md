# Does an unrelated negation change Qwen's belief answer?

Qwen2.5-14B-Instruct · Block 20 · Exploratory development study

**A preference edit can sometimes make Qwen behave as though the observer missed the move. It never produced the reverse switch at matched strength.** A seeing edit worked in both directions. The results support a shared component. They leave its interpretation open because the two contrasts also share grammatical form, position and a positive versus negative distinction.

![Cosine similarity before and after projection, and causal success with equal-length edits](evidence/preference/preference.png)

The [32-verb follow-up](negation.md) broadens the comparison beyond liking. The [component analysis](negation-margins.md) tests each part of the seeing edit separately.

## What changed when we edited a story?

Each cell counts strict switches to the intended box among originally correct answers. There are 56 changed histories in each language, tried in both directions. A single model saw translations of the same histories. Summing counts across languages describes the runs and does not create independent samples.

| Edit at the observation clause | English | French | Mandarin |
|---|---:|---:|---:|
| Seeing | 91/111 | 107/110 | 107/109 |
| Preference at measured length | 7/111 | 26/110 | 0/109 |
| Preference matched to seeing length | 8/111 | 23/110 | 10/109 |
| Matched preference after removing the seeing component | 0/111 | 0/110 | 0/109 |
| Matched preference with sign reversed | 0/111 | 0/110 | 0/109 |
| Matched random direction | 0/111 | 1/110 | 0/109 |

The matched preference shift succeeded **41/168** times when removing access and **0/162** when adding it. The seeing shift scored **159/168** and **146/162**. After requiring all three unrelated choices to remain unchanged, the seeing shift retained 77, 97 and 100 successes respectively. The matched preference shift retained 7, 22 and 10. The full English seeing edit disturbed 15/112 unrelated-object answers, missing the 90% stability threshold. This is a diagnostic of what can change an answer.

The preference shift was active on its own task. At measured length it switched 36/54, 30/99 and 41/96 initially correct preference answers. English started near half correct, limiting that check. The seeing shift itself changed preference answers to their opposites in 26/54, 48/99 and 31/96 cases. This weakens claims of strict task specificity.

### What happens if we keep only the four seeing coordinates?

| Edit restricted to the four coordinates | English | French | Mandarin |
|---|---:|---:|---:|
| Projected seeing | 110/111 | 101/110 | 107/109 |
| Projected preference | 5/111 | 7/110 | 0/109 |
| Projected preference scaled to projected seeing length | 81/111 | 54/110 | 102/109 |

Selecting the component that aligns with seeing and amplifying it by roughly 3.1×, 2.2× and 4.1× respectively can make the preference shift effective. This procedure uses information about seeing twice, in the chosen coordinates and in setting the scale. It cannot establish that an ordinary preference statement transfers a belief.

[Full counts and intervals](evidence/preference/causal.csv) · [Paired comparisons](evidence/preference/paired.csv) · [Figure PDF](evidence/preference/preference.pdf)

## What did “a quarter as large” measure?

Let **p** be the mean activation for “likes” minus the mean for “does not like,” and **a** the reference seeing shift. The earlier analysis measured the part of **p** pointing along **a**, in units of **a**. The formula is

$$
\frac{p \cdot a}{a \cdot a}
= \frac{\lVert p\rVert}{\lVert a\rVert}\cos(p,a).
$$

For the original result, **a** came from 192 fit contrasts pooled across three languages. Both vectors were already compressed to four coordinates selected for seeing. The preference clause came last. Each language had 112 preference comparisons across 56 stories and two observation states. The correct belief answer stayed fixed in all 112.

| Language | Preference length | Reference length | Length ratio | Cosine | Projection |
|---|---:|---:|---:|---:|---:|
| English | 15.60 | 60.07 | 0.260 | 0.965 | 0.250 |
| French | 25.50 | 60.07 | 0.425 | 0.899 | 0.382 |
| Mandarin | 12.50 | 60.07 | 0.208 | 0.975 | 0.203 |

The original English value was 0.250449 before rounding. It measures the average change in a model signal. It counts neither answers nor a fraction of the model's reasoning.

## What was left out of the four coordinates?

This comparison uses the **same pairs of full vectors** before and after projection. They were fitted for the causal experiment from 64 separate histories per language. Each vector concatenates activations at the final token of the predicate through the sentence punctuation. The English preference shift is nearly as long as the seeing shift, yet their cosine is only 0.261. Keeping the four seeing coordinates discards most of the preference vector.

| Language | Full preference length | Full seeing length | Full length ratio | Full cosine | Four-coordinate length ratio | Four-coordinate cosine |
|---|---:|---:|---:|---:|---:|---:|
| English | 68.09 | 69.49 | 0.980 | 0.261 | 0.327 | 0.963 |
| French | 83.41 | 82.69 | 1.009 | 0.418 | 0.450 | 0.945 |
| Mandarin | 54.21 | 65.80 | 0.824 | 0.215 | 0.244 | 0.981 |

The two tables use different denominators. The first uses the original pooled reference and the historical wrapper. The second uses separate within-language contrasts, with only user and assistant delimiters. [All lengths, cosines and projections](evidence/preference/geometry.csv) include a same-panel replay as a sensitivity check.

## How similar are the words themselves?

The [word study](../experiments/word_pairs.py) compared unedited predicates at block 20, independently of the four seeing coordinates. For each of 56 story prefixes per language, we stopped after the word or phrase. There was no object of the verb or question after it. The comparison averages within-prefix cosines across histories and then across word pairs. The isolated strings had no chat wrapper. We drew 12 disjoint random pairs from 24 other common verbs using seed 30. Some verbs fit the story better than others.

Each cell shows **raw token mean / mean after normalizing each subtoken**. Normalizing the completed vector leaves cosine unchanged, which we verified on every comparison. Pooling normalized subtokens changes how much each token contributes.

| Word pairs | Context | English | French | Mandarin |
|---|---|---:|---:|---:|
| Target predicates | Isolated | 0.9999 / 0.749 | 1.000 / 0.737 | 1.000 / 0.895 |
| Same predicates | Story | 0.602 / 0.602 | 0.552 / 0.550 | 0.598 / 0.598 |
| A and its negation | Isolated | 0.9999 / 0.739 | 1.000 / 0.696 | 1.000 / 0.871 |
| A and its negation | Story | 0.777 / 0.766 | 0.849 / 0.842 | 0.845 / 0.842 |
| Random verbs | Isolated | 0.9999 / 0.804 | 1.000 / 0.803 | 1.000 / 1.000 |
| Random verbs | Story | 0.591 / 0.590 | 0.600 / 0.599 | 0.522 / 0.522 |

The target set was “sees,” “likes,” “witnesses” and “misses.” English and Mandarin each give six distinct pairs. The French form *voit* served twice, leaving three distinct pairs after deduplication. Only “sees” and “likes” were paired with explicit negations. The word tests use no changed-answer denominator because they end before the question. See [all pairs](evidence/preference/words.csv) and [means](evidence/preference/word-summary.csv), including last-token results.

| English words in identical story prefixes | Mean cosine |
|---|---:|
| sees / likes | 0.581 |
| sees / witnesses | 0.757 |
| sees / misses | 0.627 |
| likes / witnesses | 0.475 |
| likes / misses | 0.575 |
| witnesses / misses | 0.593 |
| sees / does not see | 0.796 |
| likes / does not like | 0.759 |
| does not see / does not like | 0.927 |

### Do the changes point in the same direction?

Subtract the negated phrase from its affirmative version separately for seeing and liking. Then take the cosine of the two differences. This isolates what changed between the two phrases. The last column uses the same operation on 12 randomly paired verb differences, averaging over their 66 distinct comparisons. These share verbs, so the 66 comparisons are dependent. Their signed mean depends on random ordering.

| Language, in stories | Raw endpoints | Normalize before subtraction | Random differences, raw / normalized | Mean absolute random cosine, raw |
|---|---:|---:|---:|---:|
| English | 0.408 | 0.559 | 0.006 / 0.007 | 0.063 |
| French | 0.362 | 0.450 | 0.014 / 0.015 | 0.076 |
| Mandarin | 0.200 | 0.219 | 0.003 / 0.002 | 0.097 |

There is a shared component. English “does not see” and “does not like” share two words, which can increase similarity. The raw Mandarin contrast also falls within the observed random range of −0.282 to 0.279. These comparisons concern the predicate alone. The edits cover additional positions through the sentence end. [Difference controls](evidence/preference/word-deltas.csv) were calculated in a [separate recount](../experiments/word_recount.py).

### Why are isolated raw cosines so high?

In English, the median length of the unprefixed predicate vectors was about 9,485 versus 85 inside a story. A large shared first-position signal dominates even a random comparison. In a follow-up we kept the same token IDs and put one newline before them, excluding it from the average. We also looked up the input embeddings before running the decoder. The following entries are cosines of raw token means.

| English pair set | Bare block 20 | Newline then block 20 | Input embeddings | Story block 20 |
|---|---:|---:|---:|---:|
| Target predicates | 0.9999 | 0.667 | 0.299 | 0.602 |
| A versus its negation | 0.9999 | 0.739 | 0.107 | 0.777 |
| Random verbs | 0.9999 | 0.726 | 0.092 | 0.591 |

The near-unit values do not tell us that these words mean the same thing. [All three languages](evidence/preference/prefix.csv) show a drop for random verbs with the [newline control](../experiments/word_prefix.py). The bare strings and the prefixed version are both unusual inputs for a chat model. Tokenization can also split related forms differently.

## How were the edits made?

The study uses the corrected [ablation panel](qwen-ablation.md). Separate seed-30 fit stories supplied paired states. In each language the preference clause replaced the observation clause for the preference fit. The object of liking was a song in English and French and a concert in Mandarin. We used the original forms of “sees” and “does not see.” In each case we subtracted the negative state from the positive state, then averaged the 64 differences. No evaluation answers entered that fit.

The model read a regular observation story. We added the shift at the observation clause for a missed move and subtracted it for a seen move. The experimenter supplied the sign and the location. The same change was made before asking each question. No preference clause appeared in these recipient belief prompts. The separate preference check asks about liking, using a story that replaces the observation with a preference. It tests a different answer.

Each language has **56 changed pairs and 112 directed trials**. A success requires an originally correct answer that strictly switches to the correct box for the opposite state, beating both alternatives. Ties count as failures. Joint successes also keep the mover, physical and unrelated choices unchanged. Their gold answers change in 0/56 pairs. The paired 95% intervals resample all 28 linked history pairs 5,000 times, conditional on the fitted directions. Histories are reused development examples, with no locked data or independent fluent-language approval.

## Reproduction and checks

The [runner](../experiments/preference_edit.py) applies edits before the question. The [recount](../experiments/preference_recount.py) reconstructs the contrasts and the strict, unconditional and joint outcomes from saved activations and choice logits. The first job stopped during historical verification before interventions. The second stored the replay separately and resumed after 17 Mandarin batches. It checks matching run manifests and batch IDs on resume. The timed portion of a resumed job omits earlier computation.

All 20,160 trials were recounted. Compared with the earlier ablation archive, 3/672 unedited English choices and no French or Mandarin choices changed. Each edit uses its own run's unedited results.

The earlier corrected-palette polarity input digest, record order and token positions matched. The replay did not exactly reproduce the archived four coordinates. Relative L2 discrepancies were 0.47% English, 0.42% French and 0.51% Mandarin. The largest single-coordinate differences were 0.1945, 0.1668 and 0.2288, above the 0.001 replay tolerance. The original measurements above come from archived coordinates. On the separate replay, full-vector cosines against the same panel's seeing contrast were 0.212, 0.400 and 0.207. In the four selected coordinates those same contrasts gave 0.930, 0.931 and 0.972. No replayed vector supplied a causal edit.

Use a verified local Qwen snapshot and the original components, common-donor, polarity and ablation archives. Use fresh run IDs and run one GPU command at a time.

```bash
source env.sh
export PYTHONPATH=src:. QWEN_PATH=/root/models/Qwen2.5-14B-Instruct HF_HUB_OFFLINE=1
uv run --frozen python -m experiments.preference_edit --out runs/preference-replica
uv run --frozen python -m experiments.preference_recount runs/preference-replica --out results/preference-replica
uv run --frozen python -m experiments.word_pairs --out runs/words-replica
uv run --frozen python -m experiments.word_pairs --out runs/words-replica --table results/preference-replica
uv run --frozen python -m experiments.word_recount runs/words-replica results/preference-replica
uv run --frozen python -m experiments.word_prefix --out runs/words-prefix-replica --words runs/words-replica --table results/preference-replica
```

[Developmental figures for Apertus](development-plots.md) are based on a different model and task.
