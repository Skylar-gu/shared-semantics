# Research reports

[Current findings](../context/findings-so-far.md) · [Evidence directory](evidence/README.md) · [Research notes](../context/README.md) · [Reproduction guide](../REPRODUCING.md)

Start with the question you want to answer. Within each section, the first links give the most direct results. Earlier reports retain the denominators and decisions in force when they were written. A design describes a planned comparison. The linked results and audits establish what actually ran.

## Does the visibility edit depend on negation?

| Read | What it covers |
|---|---|
| [Unchanged answers and the exact split](negation-margins.md) | Where the 147 original-box answers went in score space and when the two parts only worked together. |
| [32-verb comparison](negation.md) | Removing a shared polarity direction, preserving edit strength, and repeating matched random rotations. |
| [Preference and word pairs](preference.md) | What “a quarter as large” means, cosine baselines and the first-token artifact. |
| [Erasure and shuffling](qwen-ablation.md) | Does disrupting a signal fitted on two other languages impair unedited answers? |
| [Original alignment](visibility-cosines.md) and [wording controls](bridge.md#is-the-shared-qwen-direction-picking-up-negation) | Cross-language geometry, “misses,” reversed negation and unrelated preferences. |

## Does a donor transfer a belief or a simpler cue?

| Read | What it covers |
|---|---|
| [Six new transfer directions](audit-fixes.md) and [competing explanations](audit-controls.md) | Fresh vocabulary, a held-out recipient language, fixed directions, alternative rules and failed controls. |
| [French donor into English](bridge.md) and [training series](part2-series.md) | How the earlier donor result relates to a fixed shift with its sign supplied. |
| [Transfer maps](map-audit.md) and [follow-up controls](iteration.md) | Donor length, shuffled maps, destination timing and the independent NeMo replication. |
| [Where the edit fails](mechanism-results.md) | Location and visibility interventions tested together. See the [factorial design](factorial-design.md), [three-move oracle](oracle-design.md) and [relational probes](relational-design.md). |
| [Single-witness selectivity](selectivity.md) and [stationary-object audit](specificity-audit.md) | Which other answers changed under the first edits and how the loss function affected them. |

## Which person or object changes?

| Read | What it covers |
|---|---|
| [Two-witness donor](role-donor.md) and [selected-witness edit](bridge.md#can-an-edit-leave-the-other-witness-alone) | An independent donor must supply the assignment in the first test. The experimenter chooses the clause in the second. |
| [Option order and translation](order-consistency.md) | All six displays, agreement on specific errors, question placement and averaging scores. |
| [Recipient languages and Mandarin replication](recipient-binding.md) | Why changing donor strength can change the outcome. The fresh local test uses 96 new pairs. |
| [French object controls](french-binding.md) and [15 original examples](french-15.md) | Occupied destinations, changed names and whether stationary-object changes were mistakes or repairs. |

## When does the ability appear?

| Read | What it covers |
|---|---|
| [Six Apertus checkpoints](development-plots.md) and [paired counts](bridge.md#when-did-apertus-clear-the-original-two-box-task) | Original two-box stories, model answers, classifier readouts and worked examples. |
| [Checkpoint transfer](part2-series.md) and [localization pilot](part2-pilot.md) | Separate vocabulary panels, ordinary questions, magnitude checks, witness assignments and transfer screens. |
| [Original checkpoint comparison](development.md) | Early and late anchors and the limits of reversing one classifier score. |
| [Checkpoint inventory](developmental-candidates.md), [decoder protocol](proposal-probes.md) and [NeMo design](nemo-design.md) | What each model or checkpoint can test. |

## Which prompts and languages work?

| Read | What it covers |
|---|---|
| [Two-move examples and repetition](two-move-icl.md) | The historical single-object task, 85 changed pairs, 55 handoffs and Mandarin scoring. |
| [Placement](placement.md), [monolingual comparison](monolingual-prompts.md) and [reminder replication](prompt-study.md) | One-move tests on separate development draws of 55 and 52 changed pairs. |
| [Language screens](languages.md), [Mandarin review](mandarin-review.md), [Kiswahili follow-up](kiswahili-design.md) and [three-language design](african-language-design.md) | Prompt comprehension, code choice and the limits of the current language panels. |
| [Translation audit](african-prompt-audit.md) and [review forms](review/README.md) | Machine checks and materials for independent readers. The [pilot sheet](language-review.md) and [prompt sheet](prompt-review-sheet.md) preserve earlier examples. |
| [Prompt literature](prompt-literature.md) and [worked-example review](prompt-icl.md) | Evidence and design considerations behind the prompt experiments. |

## What was audited?

- The [December 31 audit](audit-2026-12-31.md) records the concerns before the [responses and new checks](audit-fixes.md). Some open items were resolved in the later work above.
- The [December 30 status](dec30-status.md), [replication review](replication-readiness.md) and [queue output](queue-results.md) are historical snapshots.
- The [pilot](pilot.md) and [independent replay](independent-audit.md) identify the original task, changed histories and scoring. The newer pilot uses different worlds.
