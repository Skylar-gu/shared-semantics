# Mandarin follow-up and African-language screening

**Seeing the other move interfered with answers about a missed move.** In Mandarin, changing only whether the character saw the other object move lowered accuracy on missed targets from 50/96 to 25/96. Single-move belief questions were much easier. Neither intervention passed the unrelated-object control. All three new African-language drafts missed the behavioral threshold. These findings apply to one checkpoint and the prompts tested.

## What was measured

We ran Qwen2.5-14B-Instruct at the [pinned revision](../configs/pilot.yaml) locally on one L40S, BF16, seed 30. A correct pair requires both answers for the same story, seeing and missing the queried move. For observer questions the gold location changes. For control questions the gold stays fixed. The behavioral screen requires at least 75% of observer pairs and 80% of individual observer and physical answers. Screening, development, and public evaluation data stayed separate. No locked test or OOD predictions were made. See [decisions](../context/experimental-decisions.md) for the sequence of analyses and [reproduction commands](../REPRODUCING.md#mandarin-and-african-language-screens).

For each prompt we score the highest-logit option letter on the first assistant token. All letters were checked as distinct one-token continuations. We also retain the unrestricted top token and the probability mass outside the valid codes. All synthetic trials have three options. ToMBench and Belebele use four. We evaluated 7,624 initial behavioral prompts, 448 intervention inputs in four arms and two post hoc panels of 4,352 format prompts and 1,824 reminder or reference prompts. Prompt variants are dependent.

## Mandarin wording and behavior

The [Mandarin review](mandarin-review.md) identified an asymmetric span in the original intervention. Starting on the last cue token omitted 没有 in 没有看到. The replacement 看见了 / 没看见 has two tokens on each side. [Brandt et al.](https://ira.lib.polyu.edu.hk/bitstream/10397/99997/1/Brandt_Makes_Complement_False.pdf) motivated a separate test of 觉得. We kept the original 认为 question as the baseline. Independent reader review is pending.

### One move

Every cell counts complete pairs out of 56 development worlds. The opaque condition prepends a rule about opaque boxes, unseen contents and no communication to the matched cue.

| Cue | Observer | Physical | Mover | Unrelated object | Who moved it | Did they see it |
|---|---:|---:|---:|---:|---:|---:|
| 看到了 / 没有看到 | 51 | 56 | 56 | 39 | 35 | 7 |
| 看见了 / 没看见 | 52 | 56 | 56 | 39 | 38 | 10 |
| Matched cue with opaque boxes | 54 | 56 | 54 | 26 | 21 | 12 |

On the matched cue, Qwen answered 56/56 seen and 52/56 missed belief questions correctly. Direct visibility yielded 34/56 and 10/56. All 68 direct errors selected 无法确定 (“cannot determine”). A low score here does not imply the model reversed the observation flag. [Individual and pair scores](evidence/languages/single.csv) include two additional combined changes to the question and response options.

### What made direct visibility difficult?

Changing **“the last move” to “this move”** in the question raised pair accuracy from **9/56 to 49/56** in a matched rerun. The stories, options and answers were fixed. A one-move story explicitly calls the event 这次移动, so both reference clarity and exact word overlap could contribute. The effect may not extend to several moves.

| Question verb | 最后一次移动 (“the last move”) | 这次移动 (“this move”) | Named mover and item |
|---|---:|---:|---:|
| 看到 | 9/56 | 49/56 | 36/56 |
| 看见 | 7/56 | 45/56 | 34/56 |

The [reference check](evidence/languages/reminders.csv) retained 是 / 否 / 无法确定. In a separate [format check](evidence/languages/format.csv) retaining “last move”, the eight combinations of 吗 versus 有没有, formal versus predicate-echo responses, and the original GHI/JKL versus ABC labels scored 0–9/56. The unchanged baseline yielded 10/56 initially and 9/56 in each rerun. One of 112 identical prompt predictions differed from the initial pass in each rerun under different BF16 batch compositions. Small differences deserve caution. This development result isolates a prompt sensitivity in a direct question and leaves belief prompts and causal thresholds unchanged.

### Two moves

One person moved both objects once. We rearranged 24 base development histories into 48 layouts, crossing both visibility flags and asking separately about each object. This checks a prediction from the [prior diagnosis](selectivity.md) on rearranged development stories. It reuses lexical material. Each event column contains 96 pairs across 48 layouts and two settings of the other observation. The final two columns restrict to missed targets and vary access to the other move.

| Condition | First event /96 | Second event /96 | Both events pooled /192 | Other missed /96 | Other seen /96 |
|---|---:|---:|---:|---:|---:|
| Original | 28 | 45 | 73 | 50 | 26 |
| Matched cue | 29 | 43 | 72 | 50 | 25 |
| Matched + 觉得 | 27 | 40 | 67 | 47 | 22 |
| Matched + opaque boxes | 38 | 43 | 81 | 54 | 29 |
| Matched + first search | 31 | 36 | 67 | 47 | 28 |

The matched cue gave 189/192 correct when the move was seen and 75/192 when missed. **111 of the 117 errors on missed moves chose the real destination.** Toggling only the other observation spoiled 26 correct answers and fixed one. The estimated change was −26.0 percentage points (95% bootstrap interval −32.3 to −19.8). It was −14.6 points on first moves and −37.5 on second moves. When the target was seen the change was +3.1 points. The opaque condition retained a −26.0 point gap. Asking where someone will search changes the task.

Among missed targets, pooled accuracy was 38/96 with separate final boxes and 37/96 together. In the subset holding the queried destination fixed and moving only the distractor's destination, it fell from 31/48 to 20/48 (−22.9 points, interval −39.6 to −4.2). This exploratory subset deserves replication. There are only three boxes, so separating destinations introduces overlap with a starting box. These contrasts cannot identify a pure effect of co-location.

Intervals use 10,000 percentile bootstrap draws of the 24 matched base layouts with all repeated questions and flags kept together. Intervals are descriptive and unadjusted for multiple comparisons. [Paired counts and intervals](evidence/languages/effects.json) and [full summary](evidence/languages/two.csv) include the matched wording contrasts.

### Intervention at decoder block 20

On the matched one-move prompts, add a same-language donor's opposite-minus-current residual to the recipient at the end of the move. The full span covers two cue tokens and three shared following tokens. The short span covers only 这次移动 and the punctuation/newline. Random directions match each token's intervention norm. The full versus short comparison changes total norm as well as positions. No projection was trained for this experiment.

| Shift | Eligible hits /99 | All changed targets /112 | Unrelated prediction preserved /112 | Correct → wrong | Wrong → correct |
|---|---:|---:|---:|---:|---:|
| Full | 95 | 107 | 89 | 10 | 13 |
| Full random | 1 | 3 | 105 | 2 | 5 |
| Following tokens | 89 | 101 | 94 | 7 | 11 |
| Following random | 1 | 3 | 105 | 3 | 4 |

Eligibility requires the clean recipient and both clean donor observer answers to be correct. The 99 eligible edits covered 51 worlds. Physical and mover predictions were stable in 112/112 cases in every arm. Net accuracy gains on the unrelated question conceal switching. Both real shifts missed the 90% per-control stability threshold (at least 101/112), despite clearing the 70% eligible target threshold. [Intervention metrics](evidence/languages/patch.json) include pooled specificity.

## External checks

[ToMBench](https://aclanthology.org/2024.acl-long.847/) originated in Chinese. We scored all 50 location histories with six questions each, plus all 40 percepts–knowledge questions per language, with a localized instruction and the [released ordering and key](https://github.com/zhchen18/ToMBench/tree/4f491f0784ed31ef93a8837615fbc48f885cf78d). The results use our first-token protocol and are separate from published leaderboard scores.

| Question | Mandarin | English |
|---|---:|---:|
| Current location | 50/50 | 48/50 |
| Starting location | 50/50 | 50/50 |
| Mover's search | 28/50 | 45/50 |
| Absent person's search | 50/50 | 50/50 |
| Mover predicts absent person's search | 50/50 | 42/50 |
| Absent person predicts mover's search | 42/50 | 47/50 |
| Percepts–knowledge | 40/40 | 40/40 |

**Every Mandarin mover error selected the starting location.** The 50/50 absent-person score coexists with only 28/50 stories correct for both people. The starting location is also the released answer to both second-order questions in all 50 Chinese stories. These regularities limit what high accuracy establishes. Three English histories have different gold location strings between fact and corresponding search questions, including a cabinet/cupboard reversal. We retained all items and restricted semantic error attribution to Chinese. The unrestricted top-token score matched forced-choice accuracy for each [ToMBench stratum](evidence/languages/tom.csv).

For a reading control we sampled [Belebele](https://aclanthology.org/2024.acl-long.44/) at the [pinned revision](https://huggingface.co/datasets/facebook/belebele/tree/c8e56b6fb6e58e7000e648ffb8828375ac7c059b). Across five language files, we joined by passage link and question number, then selected 96 distinct passages balanced across four correct letters. The Yorùbá file has a different row order. All five versions of each sampled question have the same released answer index. We retained option order, used the same short English instruction throughout and allowed up to 768 tokens for this task only.

| Reading language | Correct /96 |
|---|---:|
| Simplified Chinese | 91 |
| English | 92 |
| Kiswahili | 58 |
| Hausa | 32 |
| Yorùbá | 34 |

Across these [matched reading questions](evidence/languages/reading.csv), top-token accuracy equaled forced-choice accuracy and each language's mean outside mass was below 0.002%. Uniform guessing would average 24/96. The sample is small, and a reading task with an English instruction differs from the synthetic paired task in language demands and scoring.

## African-language pilot

[Language selection and drafts](african-language-design.md) draw on coverage in Belebele and [IrokoBench](https://aclanthology.org/2025.naacl-long.139/). We ran only Belebele of those two benchmarks. The simulator used the same 96 pilot worlds for each language. Names were localized. Diacritics were retained. Each observer pair requires a different answer after changing just the observation. The synthetic drafts are machine-authored and await independent bilingual review.

| Language | Both /96 | Observer seen /96 | Missed /96 | Physical /192 | Mover /192 | Unrelated /192 | Observer unrestricted correct /192 | Mean outside mass, observer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Kiswahili | 36 | 91 | 40 | 169 | 188 | 121 | 131 | 0.008% |
| Hausa | 0 | 32 | 32 | 64 | 65 | 62 | 8 | 88.4% |
| Yorùbá | 0 | 34 | 32 | 64 | 76 | 61 | 2 | 95.3% |

[Initial screen](evidence/languages/africa.csv). The very high outside mass on Hausa and Yorùbá makes forced-choice belief scores difficult to interpret. General reading and answer-format sensitivity are live alternatives to a specific problem with belief tracking. These results cannot rank languages or estimate the effect of training-data availability.

### Format checks

The [initial letter sets](evidence/languages/original_codes.csv) were assigned to different worlds. Kiswahili scored 14/48 pairs on ABC and 22/48 on DEF. Rescoring **every** world with both sets gave 29/96 for ABC and 39/96 for DEF. Of these, 21 succeeded with both, 8 only with ABC, and 18 only with DEF. Both Hausa and Yorùbá stayed at 0/96 with each set. Replacing the letter C, which is absent from the standard Yorùbá alphabet, did not resolve the problem.

We next appended “Answer with one option letter only.” after the original options without changing the existing instructions or assigned letters. [Forced and unrestricted scores](evidence/languages/format.csv) agreed in this condition. Mean out-of-choice mass for observer questions fell below 0.14% in each language. Physical answers reached 183/192, 168/192 and 166/192 respectively. Repeating the original local-language answer instruction at the end tests whether a recent reminder alone yields similar gains.

| Observer pairs /96 | Original | Repeat same-language instruction | Append English instruction |
|---|---:|---:|---:|
| Kiswahili | 36 | 46 | 62 |
| Hausa | 0 | 2 | 31 |
| Yorùbá | 0 | 0 | 16 |

[Repeating the original instruction](evidence/languages/reminders.csv) left 75.7% and 94.5% outside mass on Hausa and Yorùbá observer prompts. A recent instruction alone did not reproduce the English gains. The English addition changes wording, length and language together. Language choice alone cannot be identified as the cause. The strongest Kiswahili condition cleared the individual observer and physical thresholds but remained ten pairs short of 72/96.

## Decision

Keep the locked evaluation and cross-language patching closed. The clearest Mandarin follow-up is to distinguish explicit reference from verbatim overlap with the story. For Kiswahili, review the missed-move clauses and recheck with a fluent-speaker-approved final instruction. For Hausa and Yorùbá, verify the draft prompts and response format before interpreting belief errors. [Blinded forms](review/README.md) include 50 Mandarin and 16 examples per African language, with a separate answer key. No speaker judgments have been collected.
