# Which single-language prompt scored highest?

**Two examples, seen first and missed second, had the highest average at 195/330 (59.1%).** The opposite order reached 191/330 (57.9%). The estimated difference of 1.2 percentage points has a paired 95% bootstrap interval of −2.4 to +4.8. The evidence favors using examples overall, with no clear universal order. Compared with the same option-letter reminder alone, seen-first gained 6.4 points (2.4 to 10.6) and missed-first gained 5.2 (0.9 to 9.7).

## Observer pairs correct out of 55

| Language | Original | Option letter | One letter | One word | Missed first | Seen first |
|---|---:|---:|---:|---:|---:|---:|
| English | 50 | 51 | 52 | 48 | **55** | **55** |
| French | 50 | 50 | 52 | 54 | **55** | **55** |
| Mandarin | 54 | 53 | **55** | 52 | **55** | **55** |
| Kiswahili | 8 | 11 | 10 | 12 | 17 | **25** |
| Hausa | 8 | 8 | 7 | **9** | 8 | 4 |
| Yorùbá | **2** | 1 | 1 | 0 | 1 | 1 |
| Equal-weight mean | 52.1% | 52.7% | 53.6% | 53.0% | 57.9% | **59.1%** |

For one shared recipe use a complete answered story where the observer saw the move, then a different answered story where they missed it, then the unanswered target. Each has the same question type and ends with the localized option-letter instruction. Use just the correct code after each demonstration. The [renderer](../src/shared_computation/prompt_panel.py) defines the exact wording. The [review sheet](prompt-review-sheet.md) shows the opposite order in item 5.

## Controls and interpretation

The first three languages cleared the original gate under every condition. Both ICL orders got 110/110 observer and 110/110 physical answers in each. For Mandarin a single-letter reminder alone tied both orders. The gate requires at least 42/55 pairs and 88/110 correct answers each for observer and physical questions.

| Language | Highest pair condition | Observer /110 | Physical /110 | Gate |
|---|---|---:|---:|---|
| Kiswahili | Seen first | 79 | 101 | Fail |
| Hausa | One word | 59 | 64 | Fail |
| Yorùbá | Original | 49 | 47 | Fail |

The order advantage comes from eight extra Kiswahili pairs offset by four fewer Hausa pairs. In Hausa, seen-first gave 99 physical answers correct but just four observer pairs. In Yorùbá it gave 18 physical answers correct. Avoid using the aggregate winner as evidence of competence in these languages. No new causal experiments were opened.

## Design and verification

Qwen2.5-14B-Instruct at the pilot revision scored 7,920 prompts on one L40S. Seed 74 supplied 55 one-move development stories after excluding histories matching seeds 30 and 73. Both observer answers change gold within every pair, while the physical answer stays fixed. All language versions share the same stories. The model received no English system text. Only model delimiters, role markers and option codes were shared. Neither original nor translated reminder scores should be compared directly to [seed 73](prompt-study.md) because stories and chat wrappers changed.

The original already requests a single letter. The other zero-shot conditions add a final line. “One word” retains letter scoring and can conflict with the original instruction. Scores rank the three options without generating text. Examples use distinct fit worlds with different correct letters, rotating answer codes without consulting target answers. Reversing the same two examples tests order. Prefixes differ across queries and may affect story activations.

The [independent recount](../experiments/prompt_compare.py) checked prompt hashes, example IDs, simulator labels, saved option logits and all 36 summaries. Intervals use 10,000 resamples of the 55 histories with languages and conditions kept together. Intervals are descriptive and unadjusted for selection. This is an exploratory ranking on one development panel. Independent fluent review and fresh replication remain pending. No locked data were used.

[Per-language counts and controls](evidence/prompts/mono74/by-language.csv) · [Overall results](evidence/prompts/mono74/overall.csv) · [Run manifest](evidence/prompts/mono74/manifest.json)

## Reproduction with fresh output directories

```bash
uv sync --frozen
export PYTHONPATH=src QWEN_PATH=/root/models/Qwen2.5-14B-Instruct HF_HUB_OFFLINE=1
uv run --frozen python experiments/prompt_screen.py --discovery --out runs/mono-prompts-74-replica
uv run --frozen python experiments/prompt_compare.py runs/mono-prompts-74-replica results/mono74-replica
```
