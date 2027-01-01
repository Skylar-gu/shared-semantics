# Does one extra line help the model track belief?

This historical zero-shot comparison appended “Answer with one option letter only.” in English to every language. Neither condition used worked examples. For current monolingual comparisons, see [all six conditions](monolingual-prompts.md).

Read the [research brief](../context/prompt-research-brief.md), [multilingual prompting and measurement review](prompt-literature.md), [in-context learning review](prompt-icl.md) and [reviewer packet](prompt-review-sheet.md).

## Fixed replication

Qwen2.5-14B-Instruct at the pilot revision, BF16, one L40S. The new development draw used seed 73. Four of 56 one-move histories matched seed 30 development on identities, locations, initial state and event history, leaving 52. This holds out stories within the development vocabulary. The same 52 appeared in each language. All 52 observer pairs change gold answer and all 52 physical pairs keep it. Each arm has 104 answers per question. There were 2,496 prompts in total.

| Language | Original pairs /52 | Reminder pairs /52 | Change in points (95% interval) | Observer /104 with reminder | Physical /104 with reminder | Pass |
|---|---:|---:|---:|---:|---:|---|
| English | 47 | 48 | +1.9 (0–5.8) | 100 | 104 | Yes |
| French | 49 | 50 | +1.9 (0–5.8) | 102 | 104 | Yes |
| Mandarin | 45 | 51 | +11.5 (3.8–21.2) | 103 | 104 | Yes |
| Kiswahili | 15 | 26 | +21.2 (11.5–32.7) | 78 | 100 | No |
| Hausa | 0 | 9 | +17.3 (7.7–26.9) | 54 | 88 | No |
| Yorùbá | 0 | 8 | +15.4 (5.8–25.0) | 56 | 93 | No |

The gate requires 39/52 pairs and at least 84/104 on each question. The same languages passed both arms. No previously correct observer pair was lost. Descriptive percentile intervals use 10,000 paired world resamples. They omit uncertainty over templates, repeated lexical combinations, models and multiple comparisons. Small English and French gains remain uncertain. See [recount from option logits and simulator labels](evidence/prompts/confirmation.csv) and [original summaries](evidence/prompts/confirmation-original.csv).

## What changed?

- **Kiswahili** already preferred a valid first letter on 104/104 observer prompts. Missed answers rose from 16 to 27 of 52. Seen answers stayed at 51. Physical accuracy fell by one. The prompt changed answer ranking even where format was already reliable. Mandarin also gained six missed answers.
- **Hausa and Yorùbá** preferred a valid option as the unrestricted first token on just 2 and 3 of 104 observer prompts respectively. Both reached 104 with the reminder. Physical accuracy rose from 46 to 88 and 29 to 93. This broad improvement makes it hard to attribute the change specifically to belief reasoning.
- Every pair score uses the best of the three letters even when another token outranks all of them. A valid initial letter does not guarantee a one-letter completion. No free generations were scored. Adding an English line changes language, repetition, specificity and length together.

## Reproduce the historical zero-shot comparison

Use a fresh output ID. This flag retains the original English system message and English reminder.

```bash
export PYTHONPATH=src QWEN_PATH=/root/models/Qwen2.5-14B-Instruct HF_HUB_OFFLINE=1
uv run --frozen python experiments/prompt_screen.py --historical-english --out runs/prompt-confirm-73-replica
uv run --frozen python experiments/prompt_recount.py runs/prompt-confirm-73-replica
```
