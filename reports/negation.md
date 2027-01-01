# Does the seeing edit survive removing a broader negation signal?

Qwen2.5-14B-Instruct · Block 20 · 1 January 2027 · Exploratory development results

**The remaining edit worked mainly in one direction.** After removing the part of the seeing edit aligned with the 32-verb average, Qwen still switched from “saw” to “missed” in 156/168 eligible trials. It switched from “missed” to “saw” in just 14/162. The full edit had scored 159/168 and 146/162 respectively. The totals describe translated versions of the same histories.

The [eight additional random controls](#eight-additional-random-directions) show why this is more than a change in edit strength. At full length, subtracting the shared component impaired switches more than rotating the edit by the same angle in every language. The verb contrasts also share grammatical wording, so the component cannot yet be identified as pure semantic negation.

![Success rates for adding and removing access separately across three languages](evidence/negation/directions.png)

The average gives the direction. We projected the seeing edit onto the average, keeping only the length that the seeing edit had along that direction. The [follow-up](negation-margins.md) tests that exact component alone and shows where the other answers went.

## Which edits worked?

Entries count strict switches to the intended location. The original clean observer got both answers right on 55/56 changed pairs in English, 54/56 in French and 53/56 in Mandarin. Both directions were tested separately. The table excludes individual answers that were initially wrong or tied.

| Shift applied to the observation clause | English | French | Mandarin |
|---|---:|---:|---:|
| Original seeing | 91/111 | 107/110 | 107/109 |
| Remove the component aligned with the liking contrast | 78/111 | 103/110 | 106/109 |
| **Remove the component aligned with the 32-verb average** | **50/111** | **54/110** | **66/109** |
| Restore the remaining shift to full length | 52/111 | 71/110 | 90/109 |
| Shorten the original without rotating it | 60/111 | 102/110 | 106/109 |
| Random rotation matching length and angle, first draw | 52/111 | 53/110 | 96/109 |
| Apply the 32-verb average alone | 52/111 | 50/110 | 51/109 |
| Apply that average at full seeing length | 56/111 | 52/110 | 61/109 |
| Apply a random verb difference at full length, first draw | 0/111 | 0/110 | 0/109 |

The 32-verb average alone switched 146/168 toward “missed” and only 7/162 toward “saw.” Both this average and the part of seeing perpendicular to it can drive many answers toward “missed.” Their success counts cannot be added to attribute a percentage of reasoning to negation. An edit can make an already fragile answer fall back to the original location.

On the main subtraction, 45/111 English, 48/110 French and 62/109 Mandarin trials switched the intended answer while preserving all three control choices. The English full seeing edit kept only 97/112 unrelated choices intact, below the 90% stability threshold. The main subtraction kept 108/112, 106/112 and 106/112 unrelated choices stable in English, French and Mandarin respectively.

### Why use a random rotation?

Subtracting a projection makes an edit shorter and changes its direction. For the length control we simply shortened the original seeing vector. For the rotation control we kept the same length and the same angle to seeing as the remainder after subtraction. We turned toward a random difference of unrelated verbs, after removing its component along seeing. This preserves exactly how much of the original direction is left. It tests whether turning away from the particular negation component matters beyond turning away from seeing in general.

On the initial draw the random rotation minus the negation-removed edit was +1.8 percentage points in English (paired 95% interval 0.0 to 4.6), −0.9 in French (−2.8 to 0.0) and +27.5 in Mandarin (20.9 to 34.0). These intervals hold the random direction fixed.

### Eight additional random directions

The similarity of the first English and French rotation results prompted a separate control run. It scored 9,408 observer prompts. Each random rotation pointed away from seeing by the same angle as the remainder after subtracting the 32-verb mean. We repeated each comparison at the reduced length and at the original seeing length. The random column shows mean flips and the minimum and maximum across eight new draws. Both arms in a row use the same prompts, batches and denominator.

| Language | Length | After subtraction | Random rotation, mean [range] | Random advantage in percentage points |
|---|---|---:|---:|---:|
| English | Reduced | 51/111 | 52.0 [52–52] | 0.9 |
| French | Reduced | 54/110 | 60.8 [54–70] | 6.1 |
| Mandarin | Reduced | 66/109 | 99.9 [93–106] | 31.1 |
| English | Original | 52/111 | 66.6 [59–78] | 13.2 |
| French | Original | 71/110 | 100.0 [95–105] | 26.4 |
| Mandarin | Original | 91/109 | 106.9 [106–107] | 14.6 |

![Paired differences between random rotation and removal of the shared polarity component](evidence/negation/rotation-gaps.png)

At full length, every sampled rotation in every language retained more successful switches than removing the 32-verb direction. This supports a causal contribution from the shared polarity component beyond sensitivity to the size or angle of the edit. At reduced length, English already lost nearly all switches toward “saw” under rotation, leaving little room to distinguish the two interventions. The benefit depended on the language and strength. Random verb differences applied on their own at full strength produced zero flips in English and Mandarin and at most one per draw in French.

The new batch layout changed no clean observer choices. It changed one unscaled English subtraction result and one scaled Mandarin result compared with the main run. All estimates use their own run's controls. The 95% intervals in the plot resample the 28 linked history pairs after averaging the eight directions within each trial. The seeds share vocabulary and stories. [Every draw](evidence/negation/rotations.csv) and [paired differences](evidence/negation/rotation-gaps.csv) are available separately.

### Stronger removal checks

Subtracting the common direction separately at each token gave 52/111, 55/110 and 69/109 switches. Removing the entire span of the 32 verb differences gave 24/111, 47/110 and 25/109. Only 2/162 trials then added access. Restoring the length raised overall success to 49/111, 52/110 and 53/109, including only 5/162 additions. This stronger removal can discard lexical and grammatical information beyond a single common signal. The [full table](evidence/negation/causal.csv) includes a separate angle control for this larger removal, unconditional outcomes, per-direction counts, ties and control stability. [Paired comparisons](evidence/negation/paired.csv) show gains and losses separately. [Download the figure](evidence/negation/directions.pdf).

## What the 32 verbs share

The [earlier experiment](preference.md) tested a single preference contrast. For this follow-up, we changed a verb from negative to affirmative in an otherwise fixed sentence. For example, “Bob does not open this package” became “Bob opens this package.” We subtracted the negative state from the affirmative one. Each language had 32 verbs, each repeated in the same eight fit histories. The groups used a package, a shirt, an apple and a pie or cake. We used parallel sets of actions translated into English, French and Mandarin. No seeing, liking or belief verb entered the average.

We kept all the hidden dimensions at every position from the final predicate token through punctuation. This gives four tokens in English and Mandarin, five in French. We averaged the signed differences equally within each language. The reference seeing direction and the single liking direction came from the earlier 64 fit histories. Each comparison here is within one language.

| Cosine with the seeing direction | English | French | Mandarin |
|---|---:|---:|---:|
| Liking alone | 0.261 | 0.418 | 0.215 |
| Average of the 32 polarity differences | **0.535** | **0.584** | **0.478** |
| Same comparison after normalizing endpoints before subtraction | 0.536 | 0.588 | 0.479 |
| Random verb differences, central 95% of draws | −0.052 to 0.053 | −0.063 to 0.062 | −0.062 to 0.064 |
| Same polarity differences with shuffled signs, central 95% | −0.140 to 0.146 | −0.110 to 0.113 | −0.124 to 0.123 |

Each random comparison used 5,000 draws. In the first, the eight verbs for each object were randomly paired without replacement, separately for affirmative and negative states. Each subtraction kept object, story and polarity fixed. In the second, we took the original 32 differences and randomly reversed four signs per object, preserving the length of every difference. The ranges describe these randomizations conditional on this verb bank.

A second comparison uses **pairs of difference vectors** directly. We compared each of the 32 individual affirmative-minus-negative verb differences against each other one. Mean cosine over 496 pairs was 0.501, 0.494 and 0.467 respectively. For the 32 within-object, same-polarity random differences used in the initial causal control, corresponding averages were 0.000, 0.002 and 0.000. These signed averages depend on orientation. Each vector appears in many comparisons, so the 496 pairs are dependent.

To check generalization, we omitted a whole object and its eight verbs, then compared each omitted verb difference with the average over the other 24 verbs. The cosine was positive for 32/32 verbs in each language, averaging 0.677 in English, 0.673 in French and 0.647 in Mandarin. The original seeing direction retained 84.5%, 81.2% and 87.8% of its length respectively after removing the 32-verb mean. Length alone cannot predict how many answers will switch. [Per-verb results](evidence/negation/verbs.csv) and [full geometry](evidence/negation/geometry.csv) include both raw and normalized endpoints.

## How to read the causal test

We changed the **edit vector**. We did not remove negation from the model. Let $s$ be the seeing direction, and $n$ the 32-verb mean. We used the part of $s$ perpendicular to $n$.

$$
s_{\perp} = s - \frac{s \cdot n}{n \cdot n}n
$$

For a story where the observer missed the move, we added this shift at the observation clause. We subtracted it when they saw the move. The experimenter supplied the sign and the location. The actual prompts always described seeing or missing a single move. None of the 32 fitting verbs appeared as an inserted clause in those stories.

Every language has 56 changed pairs, each scored in both directions. An eligible trial starts with a strictly correct observer answer. A success must then put the opposite correct box above both alternatives. Ties count as failures. Joint success additionally preserves the mover, physical and unrelated-object answers. Those three questions have 0/56 changed pairs apiece. The primary panel uses 28 linked pairs of histories. We resampled these groups 5,000 times together across edits. Intervals describe variation across histories for this fitted model and prompt set. The languages share translated histories.

## Scope and reproducibility

The main run scored 18,816 prompt and edit combinations across 14 conditions, four questions and three languages. The [prior analysis](preference.md) used six questions per story and different batch padding. Clean observer choices matched on 336/336. The full seeing edit retained its strict counts although two English observer choices differed, and joint counts changed from 274 to 276 across languages. All paired comparisons use the new run. We verified identical input prefixes at the edit sites across the four questions. With BF16 arithmetic the maximum range of applied lengths across questions was below 0.034% of requested length. The initial check for exact equality was too strict for these observed variations. The independent recount checks the original per-edit tolerance and records the post hoc numerical discrepancy.

This is a test of whether a supplied edit can change a belief answer on an explicit one-witness task. All fit histories use seed 30. The reused development panel uses seed 31, with the corrected French palette and a system-free chat wrapper. No pilot, locked or out-of-distribution worlds enter the edits. The verb forms share morphology, word order and context. French negatives end in *pas* and Mandarin affirmatives include 了 while negatives use 没有. A common direction can reflect these surface regularities, position effects or semantic polarity. Human language review remains pending.

Run from the repository root with the archived preference and ablation runs available, using a local verified model and fresh output IDs. The [runner](../experiments/negation.py) saves all states, shifts and logits, with a [separate recount](../scripts/audit_negation.py). The [geometry analysis](../experiments/negation_geometry.py) reconstructs the projections independently. The [additional random rotations](../experiments/negation_rotations.py) have a [separate audit](../scripts/audit_negation_rotations.py).

```bash
source env.sh
export PYTHONPATH=src:. QWEN_PATH=/root/models/Qwen2.5-14B-Instruct HF_HUB_OFFLINE=1
uv sync --frozen
uv run --frozen python -m experiments.negation --out runs/negation-replica
uv run --frozen python -m experiments.negation_geometry runs/negation-replica --out results/negation-replica
uv run --frozen python -m scripts.audit_negation runs/negation-replica --out results/negation-replica
uv run --frozen python -m experiments.negation_rotations --parent runs/negation-replica --out runs/rotation-replica
uv run --frozen python -m scripts.audit_negation_rotations runs/rotation-replica --parent runs/negation-replica --out results/negation-replica
```
