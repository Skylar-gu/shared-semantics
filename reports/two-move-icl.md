# Can worked examples fix the two-move failure?

31 December 2026 · Qwen2.5-14B-Instruct · Archived single-object pilot

**Four demonstrations raised English from 21 to 63 correct pairs out of 85.** The observer question was asked once. Repeating it without demonstrations scored 20. The largest gain came on handoffs, where the observer moved the object first and someone else moved it again.

| Worked examples | Question copies | English handoffs /55 | English /85 | French /85 | Mandarin bare character /85 |
|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 0 | 21 | 48 | 25 |
| 0 | 2 | 0 | 20 | 42 | 23 |
| 2 | 1 | 30 | 51 | 68 | 47 |
| 2 | 2 | 30 | 51 | 62 | 49 |
| 4 | 1 | 38 | 63 | 75 | 59 |
| 4 | 2 | 35 | 61 | 77 | 55 |

Each pair holds the story fixed except for whether the observer saw the second move. Both answers must be right. In 11 of 96 pairs the correct answer stayed the same. The 85 remaining pairs include all 55 handoffs. The [full scores](evidence/bridge/scores.csv) also count all 96 pairs, separate seen and missed outcomes, physical controls, ties, first-token agreement and outside probability.

**What changed in English?** On handoffs, the baseline got 54/55 missed and 0/55 seen cases right. With four examples it got 55/55 missed and 38/55 seen. Across all changed histories, four examples repaired 44 pairs and spoiled two relative to zero examples, a gain of 49.4 percentage points (paired 95% interval 37.6 to 61.2). Relative to two examples they repaired 12 and spoiled none. Adding repetition to four examples repaired one and spoiled three (−2.4 points, interval −7.1 to +2.4). The [paired comparisons](evidence/bridge/changes.csv) use 10,000 resamples of histories with shared indices across conditions and languages. Intervals describe this exploratory panel.

The point screen requires 64/85 changed pairs and at least 154/192 for each of observer and physical accuracy. English with four examples and one question cleared both individual thresholds (164 and 191) but fell one pair short. Repeating the zero-shot English question lowered physical accuracy from 173 to 139. French passed with two examples and one question and with either four-example layout. Its two-pair advantage from repetition at four examples has an interval spanning zero. The data support trying four examples first and asking once. The result is specific to these demonstrations.

## Which handoffs still failed?

![English pairs by examples and visibility of the first move](evidence/bridge/handoffs.png)

With four examples and one question, Qwen succeeded on **25/25** handoffs where the second mover saw the first move. Where they missed the first move, Qwen succeeded on 13/30. The latter group includes all 17 remaining handoff failures. A return to the original box was particularly hard within this group (5/18 correct, versus 8/12 with a new destination). The [breakdown](evidence/bridge/handoff-strata.csv) was calculated after seeing the results. The stories differ in more than one respect. A person moving an object after missing the preceding move can also make the story less natural. The [newer pilot](pilot.md) required both people to see the first move and excluded return paths.

## What was held fixed?

The [independent archive audit](../scripts/audit_prior.py) checked the histories and labels before scoring. The six conditions used identical targets, the original single-user chat wrapper and one initial instruction. Each demonstration in the same language used a new cast and object, the same question type as the target and a labeled color answer. Example order was seen, missed, seen, missed, with the first two retained in the four-example condition. The repetition arm duplicated only the final target question block, separated by a blank line. The [renderer](../src/shared_computation/handoff_prompts.py) specifies all wording. Counts include the effects of example identity, order and length. No model states were edited. These are separate from the newer 96 coded pilot worlds, the two-object task and the one-move ICL study.

The historical rule chooses the best first token over three candidate colors, with spelling variants in English and French and box-order tie breaking. The fresh baseline reproduced 384/384 English, 378/384 French and 381/384 Mandarin observer and physical choices. The [archived](independent-audit.md) changed counts were 21, 48 and 24. The run used different BF16 batch compositions. All comparisons use the new baseline. Independent linguistic review remains pending.

## What did Qwen actually say in Mandarin?

**Four examples cleared the numerical screen when we scored complete colors.** The original measure scores 红, for example, while the natural one-token color is 红色. No unrestricted first token matched the historical bare-character candidates in any of the 2,304 Mandarin trials. Instead, 1,155 started with a complete color. The other 1,149 started with 回答 (answer). We continued those greedily for up to five tokens from the recorded prefix and found exactly one complete color in every saved response. Three contained additional text. This post hoc measure scores the first color. It does not penalize the answer label or extra text.

| Examples | One question /85 | Repeated question /85 |
|---:|---:|---:|
| 0 | 25 | 25 |
| 2 | 49 | 51 |
| 4 | 70 | 68 |

With four examples and one question, the complete-color result was 45/55 handoffs, 166/192 individual observer answers and 192/192 physical answers. [All Mandarin scores](evidence/bridge/mandarin.csv) include both denominators. These figures concern the model's color choices and should be kept separate from historical first-token rankings. We have no independent speaker review.

## Reproduction

The 6,912 prompts ranged up to 668 tokens. Scoring took 392 seconds on one L40S with 30.8 GB peak allocated. The archived model revision and weight path follow the [pilot](pilot.md). See the manifest and raw batches in `runs/handoff-icl-v1`. Use fresh output directories for new runs.

```bash
source env.sh
export PYTHONPATH=src:. QWEN_PATH=/root/models/Qwen2.5-14B-Instruct HF_HUB_OFFLINE=1
archive=/workspace/multilingual-develop-interp-results/2026-12-30_behaviour_pilot
uv run --frozen python -m experiments.handoff_icl "$archive" --out runs/handoff-icl-replica
uv run --frozen python -m experiments.handoff_recount runs/handoff-icl-replica "$archive"
# The supplemental check reads the saved runs/handoff-icl-v1 batches.
uv run --frozen python -m experiments.handoff_zh --out runs/handoff-zh-replica
```
