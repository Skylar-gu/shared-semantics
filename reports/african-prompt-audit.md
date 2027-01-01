# Can the language checks catch a reversed observation?

31 December 2026 · Kiswahili, Hausa and Yorùbá · Pilot and development wording only

**Machine reviewers recovered the intended answers and event details on 80/80 prompts. Independent fluent-speaker approval is still pending.** A separate translation-quality model often missed a deliberate negation error. These two findings measure different abilities.

## A concrete example

The English source says “Juma does not see this move.” The actual Kiswahili clause is *Juma hakuona kitendo hicho.* For a negative control, replace only *hakuona* with *aliona*. Asha moves the key from blue to green in both versions. If Juma misses it, his answer stays **A (blue)**. If he sees it, his answer changes to **C (green)**. The actual location stays **C**. The question, speaker names, physical move and option letters stay identical. This is a deliberately mismatched translation. The earlier model scores still use the original prompts.

The same pilot story is rendered with local names in all three languages. The [answer key](review/key.csv) assigns the same codes across languages.

| Language | Missed the move · A, blue | Saw the move · C, green |
|---|---|---|
| Kiswahili | Juma hakuona kitendo hicho. | Juma aliona kitendo hicho. |
| Hausa | Musa bai ga wannan canjin ba. | Musa ya ga wannan canjin. |
| Yorùbá | Adé kò rí i tí wọ́n gbé e. | Adé rí i tí wọ́n gbé e. |

For a belief test, both versions are valid and each has its own correct answer. For the translation check, we hold the English source fixed. Only the matching version is faithful. Here is how the estimator scored the Kiswahili example.

| AfriCOMET comparison | Faithful translation | Reversed visibility |
|---|---:|---:|
| Missed, isolated clause | 0.7781 | 0.7374 |
| Missed, full prompt | 0.7143 | **0.7225** |
| Seen, isolated clause | 0.7834 | 0.7781 |
| Seen, full prompt | **0.7220** | 0.7134 |

The metric preferred the affirmative story in both full-prompt comparisons. It failed to track the negative English source in one direction. See IDs `e190e3fbd741` and `ebab567cd9ab` in the [exact comparisons](evidence/dec31/language/africomet-distinct.csv).

## What we checked

1. **Audit the simulator.** The [structural tests](../tests/test_african.py) cover 2,304 regular prompts. They independently derive the correct location and letter from events, check names, objects, role spans, visibility changes, choice order, Unicode normalization and the complete Hausa negative frame. Each language contributes 96 changed observer pairs. Physical, mover and stationary-object questions should keep their answers.
2. **Read without the key.** One separate machine reviewer per language saw the original 16 prompts without the simulator key, model outputs or other readings. Each supplied a letter, mover, observer, access status, moved object, source, destination and requested perspective before lexical research. The original form contains four histories per language. Its four movers and four moved objects cover the pilot vocabulary but only four of six destination colors. After those readings, we added eight items per language to cover the missing colors and eight more shorter or person-focused Kiswahili items. The same readers interpreted their supplements without the key. There was no second independent reader within each language. The [first 48](evidence/dec31/language/agreement.csv) and [additional 32](evidence/dec31/language/supplement-agreement.csv) matched on all eight fields. These are repeated templates and paired judgments, with no basis for a population error rate.
3. **Check the words.** Consult dictionaries, grammars and teaching materials. Record competing readings even when the answer is unchanged. Check whether each version asks about the intended person's belief, the physical location or the stationary object.
4. **Try to fool a translation-quality estimator.** [IrokoBench](https://aclanthology.org/2025.naacl-long.139/) used language coordinators and supplementary AfriCOMET quality estimation. We ran the original [AfriCOMET-QE-STL](https://huggingface.co/masakhane/africomet-qe-stl) with the official COMET model class. All three languages are covered. We localized the names in the parallel English source, retained the actual study translations and scored each distinct instruction, opening, movement, observation clause, question and option list across the 2,304 prompts. Complete-prompt comparisons use only the 48 original reviewed items. The full prompt is a harder setting for a sentence-level estimator. The negative controls reverse observation or exchange the queried person. A comparison succeeds only when the intended translation scores higher.
5. **Translate back independently.** Following the direction of the translate-test analysis in [Belebele](https://aclanthology.org/2024.acl-long.44/), we used [NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M) in a research-only sentence-level diagnostic. The model received no English text, key, model answers or demonstrations. It decoded 102 distinct sentences from the 80 reviewed prompts, excluding option lists. We inspected [all source and translated sentences](evidence/dec31/language/nllb.csv) for role, name and negation changes. The model translated isolated sentences, so it lacked context for resolving names and pronouns.

| Faithful alternative scored higher | Kiswahili | Hausa | Yorùbá |
|---|---:|---:|---:|
| Observation clause versus reversed clause | 8/8 | 4/8 | 4/8 |
| Full prompt versus reversed observation | 8/16 | 8/16 | 9/16 |
| Belief question versus changed person | 5/8 | 7/8 | 5/8 |

There were no ties. The metric preferred the intended full prompt on 25/48 comparisons. **The remaining 23 are failures of this detector on deliberately constructed pairs.** They do not measure how many source prompts are defective. The table counts both directions of matched contrasts, so the rows are dependent. [All component summaries](evidence/dec31/language/africomet.csv)

### Does the preference change when the English meaning changes?

Each history and question appears twice. The English says the observer missed the move in one version and saw it in the other. The same two candidate translations trade places. A reviewer that tracks the English should switch its preferred translation. This follow-up uses the [same saved scores](evidence/dec31/language/visibility-pairs.csv).

| Full prompts | Both faithful | Always preferred missed | Always preferred seen | Both reversed |
|---|---:|---:|---:|---:|
| Kiswahili | 0 | 6 | 2 | 0 |
| Hausa | 1 | 2 | 4 | 1 |
| Yorùbá | 1 | 7 | 0 | 0 |
| Total | 2 | 15 | 6 | 1 |

**Only 2/24 pairs were correct both ways.** In 21/24 the preferred wording stayed the same even when the English flipped. The Juma example above is one of the six cases favoring “saw” both times. This comparison checks translation fidelity on every question type. Only the six observer pairs (12 prompts) change the intended answer. Just one of these six had both translations ranked correctly. The remaining 18 pairs cover the mover, the physical location and an unrelated item. Their answers stay fixed.

### All observer questions

We repeated the comparison for **every** changed observer pair in the seed-30 pilot. The observer really does need to give two different answers on these 96 histories per language. Each pair tests the same two target stories against the two English source meanings. The 12 previously reviewed observer prompts reproduced their score preferences, with maximum score differences below 0.000001. They are included in the totals.

| Language | Faithful choice when missed /96 | Faithful choice when seen /96 | Both faithful /96 | Both faithful on the additional 94 |
|---|---:|---:|---:|---:|
| Kiswahili | 61 | 36 | 1 | 1 |
| Hausa | 50 | 48 | 3 | 2 |
| Yorùbá | 68 | 32 | 4 | 4 |

AfriCOMET ranked the faithful translation higher in **295/576** cases without ties. It tracked both source meanings in **8/288** language–history pairs. In 279 pairs it always preferred the same wording and in one pair both rankings were reversed. This metric is unreliable for detecting this small, decisive translation error inside the complete prompts. The result says nothing directly about the models' own belief accuracy. The three languages share the 96 histories.

[Full scores](evidence/dec31/language/observer-scores.csv) · [Paired rankings](evidence/dec31/language/observer-pairs.csv)

## Findings for fluent readers

- **Kiswahili.** [TUKI](https://swahili-dictionary.com/swahili-english/kitendo_kitendo) supports the action reading of *kitendo*. In the alternative *hakumwona Asha akihamisha ufunguo*, someone could miss seeing Asha while still seeing the key move. Back-translation also rendered *Juma* as “Week” on one negative sentence and *Neema* as “Grace”. Keep the event-focused version as the original and the person-focused variant as a separate task. [Readings](evidence/dec31/language/sw-machine.csv) · [Supplement](evidence/dec31/language/sw-extra-machine.csv) · [Sources](evidence/dec31/language/sw-notes.md)
- **Hausa.** [HausaDictionary](https://hausadictionary.com/makulli) records both key and lock senses of *makulli*. [Tsabar kuɗi](https://hausadictionary.com/cash) can denote cash. Check whether readers imagine one coin. Back-translation preserved the negation on all four negative witness clauses but sometimes changed names, for example Musa to Moses. [Readings](evidence/dec31/language/ha-machine.csv) · [Supplement](evidence/dec31/language/ha-extra-machine.csv) · [Sources](evidence/dec31/language/ha-notes.md)
- **Yorùbá.** [UT Austin's Yorùbá Yé Mi](https://coerll.utexas.edu/yemi/pdfs/YorubaYeMi-textbook.pdf#page=108) includes the yellow term *yẹ̀lò*. Preserve tones and underdots. The machine reviewer read the impersonal *wọ́n* as referring to the move. In isolation the translation model rendered *Adé rí i tí wọ́n gbé e* as “A crown was seen on him.” It also translated the word for key as “coconut” in three openings. The [lexical review](evidence/dec31/language/yo-notes.md) supports the fully marked *kọ́kọ́rọ́* for key. Ask whether the named observer, object and event are clear in context. A back-translation failure alone cannot settle that question. [Readings](evidence/dec31/language/yo-machine.csv) · [Supplement](evidence/dec31/language/yo-extra-machine.csv) · [Sources](evidence/dec31/language/yo-notes.md)

Across all three drafts, the opening rule restricts how someone learns about a move. Answers also rely on belief persistence and the assumption that witnessing the move reveals the destination. Ask readers to identify those assumptions before considering an explicit persistence sentence. Adding it would change task difficulty.

## Review status

Use the [original blind forms](review/README.md) with the [Kiswahili](evidence/dec31/language/sw-supplement.csv), [Hausa](evidence/dec31/language/ha-supplement.csv) and [Yorùbá](evidence/dec31/language/yo-supplement.csv) supplements. Give two readers per language only their unlabelled forms. Keep this report, machine annotations, model scores and scoring keys separate until both readers have returned their independent responses. Reconcile differences and rerun any revised templates on fresh development histories. No reader has been contacted, no speaker approval has been inferred and no historical prompt was changed.
