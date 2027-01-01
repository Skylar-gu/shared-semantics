# Kiswahili one-move follow-up

The [earlier screen](languages.md) found 36/96 both-correct observer pairs on the original Kiswahili prompts, 46/96 after repeating the Kiswahili instruction and 62/96 after appending an English reminder. The missed move was the harder case. This follow-up asks whether explicitly naming who moved what helps the model recover the starting location when the observer missed the move. We also check whether changing the reminder affects performance on the same stories.

## Design

[The generator](../experiments/kiswahili.py) reuses the 96 seed-30 pilot worlds. Keep both visibility variants, agent mention order, locations, questions, option order and assigned ABC or DEF letters. The introductory rule and initial Kiswahili instruction stay fixed. Each story appears with one of two final reminders, either “Jibu kwa herufi moja tu.” (`-sw`) or “Answer with one option letter only.” (`-en`). Only the final line varies between reminders. The English line also differs in length and explicitly mentions the options.

| Story | Observation when Juma missed the move | Queries per variant | Prompts across reminders |
|---|---|---:|---:|
| `original` | Juma hakuona kitendo hicho. | 2 | 768 |
| `short` | Juma hakuona kitendo hicho. | 4 | 1,536 |
| `named` | Juma hakumwona Asha akihamisha ufunguo. | 4 | 1,536 |

The original conditions repeat the prior reminder checks for observer and physical questions. The other versions add mover and unrelated-object questions. In `short`, each initial location gets its own sentence, followed by a statement that both people knew the locations. The move begins with *Kisha* (“then”). The sentences are shorter, though the prompt takes more tokens. The contrast with `original` combines several wording and order changes. In `named`, the only additional edit is to the observation clause. This changes verb morphology and length and repeats the mover and object names. A benefit could reflect repetition. In each pair the visibility verb alone changes, from *hakuona* to *aliona* or *hakumwona* to *alimwona*.

Each template has 96 changed observer pairs and 96 unchanged pairs per control question. Keep all outcomes and report seen and missed accuracy separately. Compare the named and generic clauses within each reminder, checking both gains and losses on matched pairs. The prior thresholds remain 72/96 correct observer pairs and 154/192 each for observer and physical accuracy. Treat any improvement on these reused pilot worlds as exploratory. No independent speaker review has been obtained. Reviewers should check whether the named clause describes seeing the transfer itself, whether either missed clause permits another source of knowledge and whether the questions convey the intended perspective.

## CPU validation

The local Qwen2.5-14B-Instruct tokenizer checked all 3,840 chat prompts and their three possible continuations. Every letter was distinct and added a single token without changing the prefix. The prompts span 214–252 tokens, 911,616 tokens in total before padding. Run `uv run --frozen pytest -q tests/test_kiswahili.py` to check pairing, role spans, gold answers, code assignments and the scope of each edit.

## First follow-up results

The original story with the English reminder was strongest at 62/96 complete observer pairs. No condition reached 72/96. On the short and named stories, Qwen usually selected the actual destination when the observer missed the move. Under the English reminder this happened in 70/96 and 64/96 missed trials, versus 20/96 with the original story. Correct physical answers rose from 183/192 to 192/192 in both conditions.

| Story and reminder | Observer both /96 | Seen /96 | Missed /96 | Real box on missed trials /96 | Physical /192 | Mover /192 | Unrelated /192 | ABC and DEF pairs /48 each |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original, Kiswahili | 46 | 89 | 53 | 32 | 173 | — | — | 17, 29 |
| Original, English | 62 | 90 | 66 | 20 | 183 | — | — | 26, 36 |
| Short, Kiswahili | 13 | 93 | 16 | 78 | 186 | 184 | 148 | 7, 6 |
| Short, English | 18 | 93 | 21 | 70 | 192 | 189 | 146 | 9, 9 |
| Named, Kiswahili | 29 | 93 | 32 | 58 | 189 | 184 | 144 | 13, 16 |
| Named, English | 25 | 94 | 27 | 64 | 192 | 191 | 143 | 12, 13 |

Each comparison below uses the same 96 worlds. “Gained” means the second condition answered both members correctly after the first failed at least one. “Lost” is the reverse.

| Matched change | Gained | Lost | Net pairs |
|---|---:|---:|---:|
| Original → short, Kiswahili | 6 | 39 | −33 |
| Original → short, English | 3 | 47 | −44 |
| Short → named, Kiswahili | 22 | 6 | +16 |
| Short → named, English | 13 | 6 | +7 |
| Original → named, Kiswahili | 12 | 29 | −17 |
| Original → named, English | 3 | 40 | −37 |
| Kiswahili → English reminder, original | 17 | 1 | +16 |
| Kiswahili → English reminder, short | 9 | 4 | +5 |
| Kiswahili → English reminder, named | 5 | 9 | −4 |

All 20 cells in the local run summary had identical counts for forced and unrestricted correct responses. The largest mean outside mass was 0.0017%. The ABC and DEF strata concern different worlds. The paired comparisons were reconstructed from `runs/behavior-followup/kiswahili/*.json`, using the gold seen location to identify the real-box answer on matched missed trials. Aggregate counts are in `runs/behavior-followup/kiswahili.csv`.

## Targeted post hoc design

The earlier changes to the beginning of the story dominated the explicit reference comparison. Return to the original story and English reminder in [a separate panel](../experiments/kiswahili_target.py). Keep the original randomized location codes and options for each of the same 96 worlds. Cross two edits to the observer question and its context.

1. Keep *aliona* versus *hakuona* fixed in both versions. Compare *kitendo hicho* with an explicit description of the moved item, for example *ufunguo ukihamishwa*. This avoids changing the observation verb or repeating the mover's name. It still changes length, syntax and object repetition.
2. Keep the question intact except for *anafikiri* versus *anadhani*. The generic cue with *anafikiri* repeats the prior original English-reminder condition for a batch-sensitivity check.

Each cue also receives the physical question and a direct question such as *Je, Juma aliona kilichotokea?* These questions are shared across both belief verbs, so each unique prompt runs once. The direct answer choices are *Ndiyo*, *Hapana* and *Haijulikani*. Shuffle their six orders independently of the location choices, eight times per alphabet. Use the same order within each pair and across both cues. The first two options can be correct. The uncertain option is a distractor. Correctly answering both direct variants would show that the model can distinguish the observation states in this response format. A direct failure could also reflect question ambiguity or yes/no response preferences. The comparison cannot identify a pure effect of negation.

Include mover and unrelated questions for the combined item and *anadhani* variant to check whether changes to both the cue and the question affect known controls. There are 1,920 unique prompts. Each observer and direct condition has 96 changed pairs. Each control condition has 96 unchanged pairs. The offline tokenizer checked every option in chat context, with 197–233 tokens per prompt and 422,976 before padding. All wording remains machine-drafted. Independent readers should verify the intended perspectives, the reference of *kilichotokea* and the observation clauses for all four objects before drawing linguistic conclusions.

## Can a reference prefix repair naturally occurring errors?

The [repair diagnostic](../experiments/kiswahili_repair.py) is post hoc. Neither the short nor the original story with the English reminder passed the observer-pair gate. This is a same-world sensitivity check on pilot prompts, with no transfer claim. The hypothesis is that some errors induced by shortening the opening reflect differences in how the shared observation clause is encoded. If so, replacing the clause ending with activations from the original opening should repair missed-move errors more often than an equally large random shift. This test cannot isolate the cause of the encoding difference. The replacement includes information about story positions, names, locations and other preceding text.

For all 96 seed-30 worlds and both visibility values, use `short-en` as recipient and `original-en` as the reference. Recompute clean scores in matched batches for the observer and physical questions. The ground truth stays that of the short prompt in every arm. There are 96 changed observer pairs and 96 unchanged physical pairs when visibility flips. The repair itself leaves all gold answers fixed.

At decoder output 20 replace every coordinate from the last subtoken of *aliona* or *hakuona* through event punctuation. The local tokenizer verified six consecutive tokens for all 768 inputs. The first is `iona` when seen or `ona` when missed, followed by ` kit`, `endo`, ` h`, `icho` and punctuation merged with a newline. This omits earlier parts of the observation verb and excludes the question, options and response. For each visibility value verify identical token prefixes through punctuation between the two questions within a template. Also verify the matched reference and recipient have identical tokens from the start of the replaced span onward for each question.

Use the reference observer prompt's six vectors for both questions in each world. Compare the matched replacement against an identity hook, an additive random shift matching the observer replacement norm separately at each token, and a replacement from the opposite-visibility reference. Share each random shift between observer and physical prompts. Norms refer to FP32 changes before the cast back to model precision. The opposite arm also alters verb subtokens, so differences can reflect lexical cues.

Count repairs among short-wrong and reference-right responses, plus all wrong-to-right changes, right-to-wrong changes, preserved predictions and both-correct pairs. Report seen and missed responses separately, including errors under both templates. A rescue selected on agreement with a correct reference can overstate the benefit on arbitrary errors. Changes to physical predictions and errors introduced on initially correct observer prompts count against selectivity.

The runner calls `run(net, tok, out, seed=30)`. It saves atomic prediction shards in `repair/`, counts in `repair-summary.json` and resource data in `repair-status.json`. CPU tests cover all four interventions, exact edit width, shared vectors, denominator handling and resume behavior.
