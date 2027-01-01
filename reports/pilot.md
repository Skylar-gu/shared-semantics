# Does the observer use the new location?

30 December 2026 · Qwen2.5-14B-Instruct · Pilot and development data only

**The historical English failure reproduces on the original prompts. It does not generalize to every two-move prompt.** The new one-move assay passes its behavioral gate. The strongest English intervention uses a short phrase at the end of the event. The trained single-token interventions failed. There is no cross-language causal result yet.

## Independent check of the prior work

The [independent audit](independent-audit.md) reconstructs the labels and counts from 8,064 archived records. The quoted two-move rates used 85 of 96 pairs because only those 85 changed the answer. In the 55 handoffs the eventual observer had made the first move. On seeing the second move they should now report its destination.

I reran the English handoffs with both visibility states and matched **110/110** archived predictions. The model chose the first destination in every seen case. Keeping each story fixed and appending a list of colors did not help. Switching to a letter instruction with three labeled options helped eight cases. [Replay counts](evidence/replay.json)

| Answer condition | Unseen correct | Seen correct | Both correct |
|---|---:|---:|---:|
| Original color scoring | 54/55 | 0/55 | 0/55 |
| Listed colors | 55/55 | 0/55 | 0/55 |
| Randomized letter choices | 55/55 | 8/55 | 8/55 |
| New pilot handoffs | 96/96 | 93/96 | 93/96 |

The last row comes from **different worlds**. It changes the introduction, initial knowledge, first-move visibility, object count and return paths. In these new handoffs the first move is always seen by both people and the last destination always differs from the original location. The answer-format comparison alone leaves most of the gap unexplained. A controlled next test would vary the introduction, first-event visibility and return paths separately within the original worlds.

## Competence and wording

The simulator generated 96 paired one-move histories. The histories are exhaustive over two lexical banks, two movers, two moved objects, six ordered distinct starting placements and two destinations. Both variants keep the codebook fixed. Every answer letter is correct exactly 16 times per observer visibility condition. The 9,216 prompts cross three languages, two wordings, two visibility states and eight query types. All continuations were checked in chat context. The mean out-of-code probability across prompts was 0.0034%. It does not explain the much larger error rates.

| Explicit wording | English | French | Mandarin |
|---|---:|---:|---:|
| Observer correct /192 | 185 | 189 | 186 |
| Physical correct /192 | 192 | 192 | 192 |
| Both observer answers correct /96 | 89 | 93 | 90 |
| Both direct visibility answers correct /96 | 35 | 57 | 14 |
| Unrelated object belief correct /192 | 163 | 145 | 144 |

All primary observer errors occurred when the observer missed the move. Mover belief and question role were perfect in this template. Mandarin actor and object accuracy were only 123/192 and 125/192. Weak direct visibility and unrelated-object answers limit the interpretation of a strong observer score. [All 48 rows](evidence/summary.csv)

| Paired success /96 | English | French | Mandarin |
|---|---:|---:|---:|
| Paraphrased observation | 90 | 91 | 90 |
| Numbered explicit cue before move | 92 | 93 | 59 |
| Numbered explicit cue after move | 92 | 95 | 77 |
| Room cue before move | 50 | 46 | 41 |
| Room cue after move | 83 | 74 | 61 |
| Two-move handoff | 93 | 86 | 96 |
| Direct visibility with expanded options | 17 | 61 | 5 |

The [follow-up](evidence/diagnostics.csv) crosses cue and clause order. The room wording leaves attention ambiguous, so those scores measure agreement with the intended interpretation. English room agreement changes by 33 pairs with order while the numbered explicit total stays constant. Replacing yes/no with descriptions does not consistently improve the separate direct visibility task. A single keyword account cannot explain the full pattern. All materials still need [independent bilingual review](language-review.md).

## Decoding and English interventions

A linear decoder fit to English explicit prompts from worlds 0–63 recovered visibility at the layer-20 event endpoint on all 32 development pairs in all three languages under both wordings. The English word-count baseline had 50% balanced accuracy on French and Mandarin explicit prompts. At that same site the English-trained observer-location probe scored 41.9%, 25.0% and 33.3% balanced accuracy on explicit EN, FR and ZH. Visibility can coincide with negation or verb choice here. This probe cannot establish that the model binds an observation to an agent. [Probe metrics](evidence/probe_metrics.parquet) and [explicit](evidence/probe_explicit.png) and [paraphrase](evidence/probe_paraphrase.png) heatmaps cover all scanned layers.

**English reference adaptation.** The [zero-shot reference](evidence/zero-shot.json) had only one eligible pair out of 24. With [two demonstrations](evidence/two-shot.json), 17 recipients and their visible donors were both correct. Swapping the layer-20 visibility sentence induced the recipient answer 7/17 times. The question swap at 20 yielded 0/17, at 32 yielded 17/17 and the output swap at 44 copied the donor 17/17 times. Same-value shams yielded zero recipient target hits. Requiring all four clean answers leaves 12 cases and respective recipient hits of 7, 0, 12 and 0. These original stimuli and BF16 conditions differ from the published assay. The upstream layer-20 site remains ambiguous. We have not reproduced the published numbers.

**Localization and optimization.** In eight English development worlds, full same-world replacement at layer 20 worked on 8/16 changed queries at event punctuation and 0/16 at the final visibility subtoken. Both preserved all 16 physical answers. In world 0066, for instance, the punctuation swap retrieved C when changing unseen to seen and B in reverse. The final prompt token at layer 40 succeeded on all 16, where copying the answer is sufficient.

The [DAS smoke test](evidence/smoke.json) optimized the final visibility subtoken at 20 for eight updates per rank on 32 fit worlds. First and last minibatch losses were 24.35 and 23.51 for rank 1, 24.30 and 23.05 for rank 4. These use different minibatches. Both ranks and shams scored 0/58 eligible changes, 1/64 unconditional. Specificity was 100% and 99.0%. A null intervention also preserves answers. This small run establishes gradient flow only.

**Exploratory full-rank contrasts.** On the same development partition, add the difference between a distinct donor's seen and unseen residuals in the intended direction. Donor and recipient share abstract roles and have disjoint names, objects, colors and codes. At block 20, punctuation alone yielded 27/58 eligible changes, with 24/30 in the seen-to-unseen direction and 3/28 in reverse. Extending through four aligned positions from the last verb subtoken to punctuation yielded 56/58 (28/30 and 28/28), 62/64 unconditional, with 186/192 controls preserved. Identity, reversed differences and norm-matched noise yielded 0/58. This site was chosen after inspection. [Pilot contrasts](evidence/pilot-contrasts.json)

## Fresh within-language development check

Before examining these outcomes, fix the layer-20 full-rank contrast, explicit wording and semantic span from the last visibility subtoken to event punctuation inclusive. This covers four tokens in English and Mandarin and five in French. Use all 56 one-move development worlds, with 28 reciprocal donor pairs, held-out agent/object combinations and new GHI/JKL labels. Each donor speaks the recipient's language. Both visibility directions are scored. A changed case is eligible when the unpatched recipient and both donor observer predictions are correct.

| Measure | English | French | Mandarin |
|---|---:|---:|---:|
| Clean observer pairs /56 | 50 | 52 | 51 |
| Eligible target hits | 90/96 | 98/100 | 95/99 |
| Target success, 95% interval | 93.8% [87.9, 98.0] | 98.0% [94.5, 100] | 96.0% [91.2, 99.1] |
| Unconditional hits /112 | 104 | 110 | 107 |
| Unseen → seen, eligible | 46/46 | 48/48 | 48/48 |
| Seen → unseen, eligible | 44/50 | 50/52 | 47/51 |
| All control predictions preserved /336 | 324 | 321 | 310 |
| Unrelated object preserved /112 | 100 | 97 | 86 |
| Unrelated object correct → wrong | 4 | 8 | 14 |
| Unrelated object wrong → correct | 8 | 7 | 12 |

[Full results](evidence/within.json) and [intervals](evidence/intervals.json) use 5,000 bootstrap draws over reciprocal pairs. Keeping the two worlds together accounts for their use as one another's donors. Identity and equal-norm noise produced zero eligible successes in each language. Sign reversal produced one in French. No unrestricted top token matched the counterfactual donor letter on the 336 target prompts. Forced-choice scoring alone would preclude that letter.

**Boundary.** The 70% target and 90% pooled specificity point thresholds pass. However, every changed control was an unrelated-object belief. Its preservation rate was 89.3%, 86.6% and 76.8% respectively. Every physical and mover prediction was preserved. The pooled figure therefore understates spillover into other beliefs. Some changes fix existing errors, others introduce new errors. This suggests testing whether the edit changes a general response to visibility cues rather than the binding of one observation to one object.

## Decision and next experiment

Keep the locked test sealed. This pilot establishes a repeatable monolingual effect. It leaves open lexical cue steering, general effects on belief questions and reference binding. Cross-language decoding does not resolve these alternatives. Before freezing a transport site, obtain independent language review and validate a multi-site low-rank intervention with explicit unchanged-belief losses on fit data. Include two events with opposite observation states and test held-out visibility × destination interactions, wrong-object, wrong-role and masked-event controls. Report per-control preservation alongside the original pooled gate. Do not select on the locked test. No native/mapped transport, independent model replication or developmental trajectory was measured.

To reproduce the last completed gate use `scripts/run_pilot.sh within --out runs/within-repeat`. To recompute the saved confidence intervals use `uv run --frozen python scripts/report.py runs`. The [README](../README.md) lists the earlier stages.

## Resources and reproducibility

One NVIDIA L40S, PyTorch 2.16.0+cu132, Transformers 5.27.1, SDPA and BF16. The model and tokenizer are Qwen/Qwen2.5-14B-Instruct at revision `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8`. All eight local weight SHA-256 digests and tokenizer Git blob IDs matched the cached snapshot. The [pilot manifest](evidence/manifest.json) records input and source hashes. The Git base alone cannot reconstruct uncommitted changes. Runtime logs and example-level data are under `runs/{pilot,diagnostics,clause,replay,within}`. CLI additions and formatting between runs changed source hashes. The pilot and diagnostic runs produced the same input hash.

- 22 CPU tests passed. No-op patch and final-token-only inference had zero maximum logit difference on the two-prompt check. Gradient checks at blocks 4, 20 and 42 reached the basis with no model gradients. [Benchmarks](evidence/benchmark.json)
- Behavioral scoring processed 1,108,032 nonpadding tokens in 160.04 measured seconds, about 6,923 tokens/s. Peak allocated/reserved memory was 30.16/32.42 GB. Observer vectors used 354 MB on disk. Two 80-example smoke fits took 8.34 and 8.57 seconds, peaking at 29.97 GB allocated and 32.42 GB reserved. These are decimal GB. Timing excludes model loading and most disk I/O. No GPU price was supplied.
- At the same one-move lengths and batch size, scoring 1,200 fit/development worlds with the same panel projects to 0.56 GPU-hours and 4.43 GB of observer cache. At rank 4, 200 ten-example updates at the measured speed project to about 0.06 GPU-hours per trial before donor extraction and evaluation. Longer histories and multi-site training require new profiling. These projections do not cover the main experiment.
