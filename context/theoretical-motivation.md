# Theoretical motivation

## Developmental question

The [collaborator's proposal](Language_Invariant_ToM_Proposal%20%281%29.pdf) distinguishes the ability to predict an agent's access from a model state and the ability to use that state interchangeably across languages. There are three separate orderings.

| Axis | Unit | What a comparison can establish |
|---|---|---|
| Pretraining | Cumulative training tokens within one lineage | When a specified ability first meets a criterion at the sampled checkpoints |
| Computation inside a checkpoint | Decoder block | Where a signal becomes readable or intervenable for the chosen measurement |
| Story processing | Token position before or after a question | Whether information is accessible at a story boundary or depends on a query |

A model that uses visual access must have some causal path from access information to the answer. It need not explicitly compute a variable that a frozen English linear classifier can read from a French story at one chosen position. Access can remain distributed across tokens, be encoded differently by language, or be retrieved only after the question. Conversely, a classifier can recover the polarity of a perception verb even when the answer follows physical recency.

In the two-box, one-transfer case let D be the destination bit and V the observation bit. The correct belief is D when V is one and 1 − D otherwise. In the plane of the two bits, opposite corners have the same belief. A single line cannot perfectly separate those classes, even though a nonlinear rule can recover every answer. Comparing a direct linear readout with a composition of two independently decoded bits tests this possibility. The rule is supplied by the researcher. It does not show the model computes a belief at the end of the story.

## Evidence needed to establish an ordering

For each sampled checkpoint and language pair, distinguish direct access readout, direct belief readout, task competence, within-language causal selectivity and cross-language interchange. Compare across languages on exactly matched recipients and donor histories. Measure reverse changes and same-value replacements. A zero contrast from subtracting an activation from itself is a pipeline sanity check. A same-value donor replacement can detect leakage from a different episode. Absolute component replacement and additive signed contrasts answer different questions.

Readout-first evidence requires a checkpoint where a frozen cross-language readout succeeds and both languages have competent, selective within-language exchanges, yet cross-language interchange is demonstrably poorer. Later checkpoints must show interchange under the same evaluation policy. An underpowered or unqualified early checkpoint leaves the ordering unresolved. For the reverse ordering, establish successful exchange while ruling out adequate performance of the specified readout with sufficient precision. This would concern that decoder class alone. Record overlaps and reversals. Sparse anchors cannot date an onset, establish monotonicity or show that one ability causes the other.
