# Update: use the best-performing prompt in every language

30 December 2026. Requested by the project owner. This was a proposal, and no threshold changes.

**Superseded later the same day.** The recipe was tested in all six languages on fresh stories and did not bring Kiswahili, Hausa or Yorùbá up to the bar. See the [replication](../reports/prompt-study.md). Current work keeps each prompt in one language. See the [single-language comparison](../reports/monolingual-prompts.md) and [example placement](../reports/placement.md). The text below is kept as written.

## What prompted it

In Kiswahili, the wording of the story changes the score a lot. All figures are correct observer pairs out of 96 on the same pilot worlds. The bar is 72.

| Kiswahili prompt | Kiswahili reminder at the end | English reminder at the end |
|---|---:|---:|
| Original story | 46 | 62 |
| Short sentences | 13 | 18 |
| Short sentences, mover and object named | 29 | 25 |

We then tried to repair the short prompt without rewriting it. We copied the model's internal activity at layer 20, at the end of the "did they see it" sentence, from the original prompt into the short one. This fixed 3 of 50 eligible errors. Random noise of matched size fixed 1. Copying activity at that one place does not carry over the benefit of the better wording. Changing the prompt itself does far more.

## Proposal

Use one prompt recipe for every language: the original story wording, with "Answer with one option letter only." as the last line. This is the best recipe tested so far in all three African languages.

| Language | Original prompt | With the English last line |
|---|---:|---:|
| Kiswahili | 36 | 62 |
| Hausa | 0 | 31 |
| Yorùbá | 0 | 16 |

## Limits

- A better prompt has not been enough. All three languages are still below 72, so edits in them stay closed.
- The recipe was chosen by comparing scores on these 96 pilot worlds. Confirm it on fresh development worlds before relying on it.
- Use the same recipe in English, French and Mandarin too. If only some languages get the English line, a difference between languages could come from the prompt. French and Mandarin have not been tested with it on this task.
- The last line is in English, so prompts in other languages become mixed-language. Report results with and without it.
- The line comes after the point where edits are made, so it cannot alter activity there. It can still change how the answer is produced. Recheck the existing edits with it.
- Fluent speakers have not reviewed the wording. Do that before more prompt tuning.

## Suggested next steps

1. Get the Kiswahili, Hausa and Yorùbá prompts reviewed by fluent speakers.
2. Run the shared recipe in all six languages on fresh development worlds, with the original prompts alongside. Keep the 75% pair bar and the 80% observer and physical bars.
3. Try edits only in languages that pass. Record the decision in [experimental decisions](experimental-decisions.md) before running.

Sources: [language report](../reports/languages.md), [Kiswahili design and results](../reports/kiswahili-design.md), [mechanism results](../reports/mechanism-results.md).
