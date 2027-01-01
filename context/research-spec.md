# Research specification

Can belief-tracking computations in large language models be causally transferred across languages?

## Scope

The [collaborator proposal](Language_Invariant_ToM_Proposal%20%281%29.pdf) adds a developmental question. Across checkpoints from one pretraining run, when can an English-trained classifier recover access and belief in other languages, and when can a donor episode change an answer selectively in another language? See [theoretical motivation](theoretical-motivation.md) for what would distinguish these outcomes.

## Evaluation criteria

The [December specification](coding-agent-spec-dec30.md) defines the causal question, controls, resource constraints and stage gates. See the [execution brief](execution-brief.md) and [pilot report](../reports/pilot.md) for the original design. The [current findings](findings-so-far.md) summarize later tests and link to the [full research record](../reports/README.md).

The [December 30th progress review](../reports/dec30-status.md) maps each original milestone to its evidence and remaining work. [December 30th, Part 2](coding-agent-spec-dec30-part2.md) specifies tests of availability, local use and cross-language interchange across decoder depth and pretraining, with question position as a separate control.
