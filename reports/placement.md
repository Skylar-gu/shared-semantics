# Where should the examples go?

Qwen2.5-14B-Instruct scored highest with the examples before the story. Asking the target question twice with no examples came close. Placing two answered examples last without repeating the target question produced the lowest scores.

Each cell counts both observer answers correct out of 55 changed histories in each language. The total is out of 330 language–history pairs. First refers to which worked example comes first. The target is the same in both orders.

| Placement | First | EN | FR | ZH | SW | HA | YO | Total | Physical /660 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No examples | — | 51 | 50 | 53 | 11 | 8 | 1 | 174 | 521 |
| No examples, repeat question | — | 51 | 51 | 54 | 18 | 12 | 4 | 190 | 525 |
| Before story | Missed | 55 | 55 | 55 | 17 | 8 | 1 | 191 | 545 |
| Before story | Seen | 55 | 55 | 55 | 25 | 4 | 1 | 195 | 548 |
| Between story and question | Missed | 13 | 14 | 15 | 0 | 4 | 4 | 50 | 384 |
| Between story and question | Seen | 14 | 9 | 13 | 1 | 3 | 0 | 40 | 361 |
| After question, no repeat | Missed | 13 | 5 | 11 | 0 | 1 | 0 | 30 | 237 |
| After question, no repeat | Seen | 4 | 1 | 6 | 2 | 3 | 0 | 16 | 233 |
| After question, repeat | Missed | 44 | 40 | 47 | 6 | 3 | 5 | 145 | 468 |
| After question, repeat | Seen | 43 | 42 | 49 | 9 | 8 | 5 | 156 | 463 |

The highest score exceeded repetition alone by 1.52 percentage points (paired 95% interval −3.33 to +6.67). Use examples first for the strongest measured English, French and Mandarin performance. For a comparison preserving the original story prefix, repetition alone was the strongest tested option overall. No placement reached the competence gate for Kiswahili, Hausa or Yorùbá.

## Why last position matters

In the no-repeat condition the user message ends with the second demonstration answer. No extra cue follows it. The model's most likely first token was a valid target option on only 282/660 observer questions with missed first and 255/660 with seen first. Repeating the target question, options and localized reminder raised these to 618 and 617. Forced-choice ranking also improved. The results are consistent with confusion about which question to answer. They do not establish that the model forgot the story.

## Checks and reproducibility

The 9,240 additional monolingual prompts reuse the seed 74 stories, example identities, code assignments and chat wrapper of the [earlier comparison](monolingual-prompts.md). The three unchanged conditions use archived scores. All new prompts matched the zero-shot token prefix through the target event punctuation. Inserting examples at that boundary retains the single newline. After-question conditions also preserved the prefix through the queried item. No activations were edited. Fluent review remains pending.

The [audit](../experiments/placement_audit.py) recomputed answers from simulator states and saved option logits and verified all prompt hashes and score summaries. Intervals use 10,000 paired resamples of histories keeping translations together. This reused development panel gives exploratory comparisons. [Per-language counts](evidence/prompts/placement74/by-language.csv) and [paired differences](evidence/prompts/placement74/paired.csv) use fewshot for missed first and reverse for seen first. Local is the monolingual zero-shot reminder.

```bash
export PYTHONPATH=src QWEN_PATH=/root/models/Qwen2.5-14B-Instruct HF_HUB_OFFLINE=1
uv run --frozen python experiments/placement.py --out runs/placement-74-replica
uv run --frozen python experiments/placement_audit.py runs/placement-74-replica results/placement-74-replica
```
