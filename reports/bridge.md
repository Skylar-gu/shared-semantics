# What can one story change in another?

31 December 2026 · Development and historical pilot data only

The [two-move prompt study](two-move-icl.md) concerns a single object moving twice. The transfer studies below use a **single move**. The key distinction is whether an intervention changes the intended answer while leaving other beliefs and facts intact. All transfer results below use the ordinary question once, unless a sensitivity check is named.

## Can one French story change an English answer in Qwen?

**Yes, on the explicit one-observer task.** We checked the completed [single-donor study](part2-series.md#does-the-donor-language-matter) against its raw logits. Qwen2.5-14B-Instruct received an English story with randomized letter answers. At block 20 we replaced four shared coordinates with those from a different episode in French. The matched comparison used that donor episode in English. The replacement values came from one donor state. The basis itself was estimated across three languages.

| Measure | English donor | French donor |
|---|---:|---:|
| Eligible strict changes | 100/100 | 100/100 |
| Changes preserving the mover, physical and unrelated answers | 95/100 | 95/100 |
| Correct counterfactual answers before eligibility filtering | 112/112 | 112/112 |

The 56 changed pairs provided two edit directions each. Eligibility required the recipient and both donor versions in both languages to be correct. The French donor worked in 49/49 missed-to-seen and 51/51 seen-to-missed trials. Same-value donors preserved 112/112 target answers. A fixed vector given the desired sign also matched all 112 French-donor predictions. These episodes permit a single binary cue. The result leaves open how the model assigns the cue to a person. See the [recount](evidence/bridge/common.csv) and [independent audit](../scripts/audit_common_donor.py).

## When did Apertus clear the original two-box task?

**The first observed English pass was 11.852 trillion tokens, and it did not persist at the next checkpoint.** The regular prompt scored 71/96 at 13.952T and returned to 94/96 at 15T. This panel has no two consecutive sampled passes for regular English. The first crossing cannot establish an irreversible learning milestone.

![English observer behavior across six checkpoints](evidence/bridge/boxes.png)

Every cell counts both observer answers right out of 96 changed histories. The main columns retain the original tie break by answer order. The strict column treats ties as failures. Each checkpoint used exactly the same questions and stories as the [original two-box study](development.md), separately from the fresh-color transfer panel below.

| Training tokens | English | English strict | English with two examples | French | Mandarin |
|---|---:|---:|---:|---:|---:|
| 210B | 34 | 26 | 0 | 27 | 3 |
| 4.200T | 66 | 64 | 96 | 15 | 34 |
| 10.172T | 54 | 52 | 52 | 82 | 58 |
| 11.852T | 96 | 96 | 88 | 91 | 79 |
| 13.952T | 71 | 71 | 81 | 80 | 95 |
| 15T | 94 | 94 | 49 | 83 | 89 |

The exploratory screen also requires 154/192 observer and physical answers. Regular English physical accuracy was 124/192 at 210B and 192/192 at every later age. French first passed at 10.172T and passed at each later sample. Mandarin never qualified on regular physical answers, with 153/192 at best and high probability outside the two color tokens. The two examples in this experiment demonstrate the observer's perspective. At 4.2T they yielded perfect English observer pairs, but only 152/192 correct mover answers. They should not be taken as evidence of general role tracking.

Between 10.172T and 11.852T English gained 42 correct pairs and lost none. The next interval lost 25 with no gains (−26.0 percentage points, paired 95% interval −35.4 to −17.7). The rise and decline survive the strict tie check. The single-pair shortfall at 13.952T does not imply a sharp underlying cutoff. See [all counts and intervals](evidence/bridge/box.csv) and [linked changes](evidence/bridge/box-changes.csv) from 5,000 resamples of histories.

**Availability and behavior separated early.** At every measured age, an English-fit block-15 ridge classifier at the final story token recovered visibility in 192/192 regular stories in each language, including at 210B. In English the direct belief classifier got 187/192 at 210B and 180/192 at 15T. The model's own English observer accuracy rose from 130 to 190. The simple classifier can read a wording cue. These measurements do not show when the model first relied on the feature or exchanged a person-specific belief across languages.

We reused the two endpoint archives and scored 5,184 completions per new checkpoint, 20,736 total, plus story-end readouts. Both tokenized input digests matched both anchors. The [recount](../experiments/box_recount.py) checked prompts, option tokens, simulator labels, margins, predicted choices, ties and per-world groupings at all six ages. Every age used disjoint fit and development identities. The same 96 development histories recur at each age.

## Did the Apertus result survive new people and colors?

We rechecked the six existing [transfer runs](part2-series.md#apertus-qualification) with the [independent audit](../scripts/audit_apertus_transfer.py). On the fresh black/yellow panel, an English-trained access decoder at block 7 recovered both flags on all 96 French pairs at each of the six ages. The model's own strict belief answers showed a different pattern.

| Training tokens | English pairs /96 | French pairs /96 |
|---|---:|---:|
| 210B | 10 | 35 |
| 4.200T | 58 | 60 |
| 10.172T | 69 | 86 |
| 11.852T | 96 | 78 |
| 13.952T | 82 | 84 |
| 15T | 92 | 84 |

At 13.952T the English red/white selection panel scored only 66/96. Both panels must qualify for bilingual exchange. The different trajectories across [panels](evidence/bridge/transfer-clean.csv) reinforce the distinction between clean answers and the [access readout](evidence/bridge/transfer-readouts.csv).

At 15T, the block-7 English intervention changed **176/187** eligible answers and kept every control stable in **168/187**. The English mover answer stayed fixed in 181/192 trials. French had 160/178 switches with its own basis but preserved only 167/192 mover answers. The requirement was 173. With an English basis in French, stability reached 171/192. A follow-up scan of blocks 5–9 also found no common pass with ordinary questions. With a mover reminder both directions qualified, so those cross-language scores depend on wording. The [ordinary-question table](evidence/dec31/regular-qualification.csv) retains all comparisons. Separate letter challenges fell short of 72/96 pairs in English and French, respectively 31 and 45 with a color mapping, 68 and 47 with directly named boxes.

## Can an edit leave the other witness alone?

[Independent behavioral checks](../scripts/audit_role_panel.py) covered all 13,824 prompts and 12 screens. Only the English viewpoint completion passed when each witness's visibility varied independently. Neither witness passed the stricter English name-swap comparison. No language pair qualified for cross-language editing.

The English-only run used the frozen one-witness direction at block 7. A single blue/green donor supplied new coordinates **at the selected witness's clause**. The experimenter therefore supplied the person by choosing the site. The question used “According to …”. Each of 96 histories had two clause orders and four visibility settings, giving 384 changed pairs and 768 directed trials. In the actual edit batches, both target answers were strictly correct for 301/384 pairs. The clean replay changed 45/3,072 choices relative to the earlier batch layout. All comparisons use the new clean batch.

| Outcome | Result |
|---|---:|
| Strict target change, eligible | 496/685 (72.4%) |
| Target change with all three controls stable | 435/685 (63.5%) |
| Other witness stable across all trials | 694/768 (90.4%) |
| Mover stable | 755/768 |
| Physical answer stable | 768/768 |
| Same-value donor preserved target | 759/768 |
| Random and reversed controls, strict wins | 2/685 and 3/685 |

There were 44 eligible ties, counted as failures. Wins included 254/330 additions and 242/355 removals of access. The point screen passed, but the history-resampled 95% intervals for target success (67.9–76.5%) and other-witness stability (88.3–92.3%) both cross their thresholds. The joint interval was 58.6–68.0%. The edit works on some stories, with substantial spillover.

A [separate recount](evidence/bridge/witness.csv) asked a stronger question. When all four original answers were strictly right, **399/602** edits flipped the intended answer and kept all others strictly right. In a post hoc order split, the other witness stayed stable in 331/384 trials when editing the first clause and 363/384 when editing the last. This sensitivity and the explicit choice of site limit the evidence for spontaneous person tracking. The local English result does not authorize a translated two-witness experiment.

## What happens at 11.852T with ordinary questions?

At this age, both local interventions passed the point thresholds on both panels. The [supplemental run](part2-series.md#ordinary-questions-at-11852t) filled in the translated comparisons that the older mover-reminder rule had skipped. On the fresh black/yellow panel, direct French → English scored 188/192 versus 189/192 locally. Direct English → French reached 132/174 versus 127/174 locally with an English basis. The mapped comparisons scored 191/192 and 138/174 respectively. Both mapped directions passed both point screens. Direct French → English preserved only 172/192 ordinary mover answers on selection, one short. None cleared all the stronger uncertainty requirements. This result at 11.852T and the failed French control at 15T rule out assuming a steady improvement. See the [full qualification table](evidence/bridge/transfer-11852.csv).

## Is the shared Qwen direction picking up negation?

**Explicit negation alone cannot explain the signal. Polarity still affects it.** At block 20 we measured the four existing shared coordinates on 56 paired development histories in each language, with no new fitting. We used the same single observer question and randomized codes as the direct-donor study. The score is the projection onto the fixed vector divided by its squared norm. A difference of 1 is the average positive access contrast on the original fit set. Values below zero mean the direction reversed. These differences are unrelated to percentage accuracy.

| Contrast | English | French | Mandarin |
|---|---:|---:|---:|
| Original seen minus missed | 1.008 | 1.037 | 0.916 |
| No explicit negation, e.g. witnesses minus misses | 0.625 | 0.549 | 0.475 |
| Negation on the seen side, e.g. does not miss minus misses | 0.094 | −0.020 | 0.127 |
| Unrelated like minus dislike, measured at preference clause | 0.250 | 0.382 | 0.203 |
| Same preference change earlier, measured at observation clause | −0.009 | −0.018 | −0.025 |

The unnegated observation contrast was positive for **56/56** changed pairs in each language. The lexical forms were “witnesses / misses”, “voit / rate” and “目睹了 / 错过了”. In the reversed comparison, the seen forms became “does not miss”, “ne rate pas” and “没有错过”. The combined difference remained positive for 56/56 English and Mandarin pairs and only 2/56 French pairs. Clean belief answers on this reversed wording remained strong at 55/56, 49/56 and 53/56 pairs respectively.

**The four positions disagreed systematically.** In all three languages the coordinate at the end of the observation predicate reversed on 56/56 reversed-wording pairs. The following demonstrative, movement noun and punctuation coordinates each kept the original sign on 56/56. The combined French result hides that split. This post hoc breakdown is evidence against interpreting a single projection as the model's belief state.

For the preference control we added a sentence about liking a song (English and French) or a concert (Mandarin, for token alignment). Each contrast holds actual visibility fixed, so **0/112** preference pairs per language change the correct answer. The last two rows average over the two visibility states. With the preference last, the frozen direction responds to that clause even though the answer should stay fixed. With the preference first, the earlier polarity change has little effect on the projection at the subsequent observation clause. Preferences can still affect outputs. With the preference first, 3/112 English, 6/112 French and 2/112 Mandarin choices changed.

This exploratory test establishes sensitivity to local wording. The negative meaning of “misses”, phrase length, lexical identity and the pragmatic reading of “does not miss” remain possible influences. The test did not remove the feature or measure whether the model needs it. See [all four coordinates and paired intervals](evidence/bridge/contrasts.csv), [the prompts](../experiments/polarity.py) and [the recount](../experiments/polarity_recount.py). Intervals use 10,000 resamples of histories for each contrast and hold the fitted direction and wording fixed.

## Reproduction and scope

The historical prompt run, Qwen seed-31 development data, original Apertus two-box stories and later Apertus transfer histories are separate. No locked or out-of-distribution records entered these runs. This comparison uses the [pilot environment](pilot.md) and [pinned Apertus series](developmental-candidates.md). An Apertus answer-code attempt ran out of memory while Qwen occupied the GPU. Its directory was preserved and the subsequent retry completed. A separately scheduled ordinary transfer job overlapped the 10.172T bridge on the same L40S, so elapsed times should not be used for throughput comparisons.

The archived polarity comparison uses version 1. See the [audit follow-up](audit-fixes.md) for the corrected French palette and paired version 2 results.

The [two-move report](two-move-icl.md) gives the ICL commands. For the other checks, run from the repository root with the archived fit and endpoint folders. Use new output IDs. The intermediate checkpoint command verifies the public revision and file hashes in RAM. Add `--local` to use the already staged matching snapshot. A loaded checkpoint needs about 16 GB of temporary host memory in addition to the GPU. The Qwen prompt validation accepts `--validate` before inference.

```bash
source env.sh
export PYTHONPATH=src:. QWEN_PATH=/root/models/Qwen2.5-14B-Instruct HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
uv run --frozen python scripts/audit_common_donor.py --out results/qwen-bridge-audit.csv
uv run --frozen python scripts/audit_apertus_transfer.py runs/transfer-{210,4200,10172,11852,13952,15000}
uv run --frozen python scripts/audit_role_panel.py runs/role-panel-15t-v1
uv run --frozen python -m experiments.witness_recount runs/role-local-15t-v1 --out results/witness-bridge.csv
uv run --frozen python experiments/polarity.py --version 1 --out runs/polarity-replica
uv run --frozen python -m experiments.polarity_recount runs/polarity-replica
for age in 4200 10172 11852 13952; do
    uv run --frozen python -m experiments.box_bridge "$age" --out "runs/box-$age-replica"
done
uv run --frozen python -m experiments.box_recount runs/proposal-early runs/box-{4200,10172,11852,13952}-replica runs/proposal-apertus --out runs/box-audit-replica
uv run --frozen python -m experiments.bridge_figures --boxes runs/box-audit-replica --out results/bridge-replica
```
