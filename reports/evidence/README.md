# Evidence directory

[Report index](../README.md) · [How to reproduce](../../REPRODUCING.md)

Use the report beside each group to identify the population and scoring rule. Files with the same language or model can refer to different histories. Original paths are retained for analysis scripts and archived citations.

| Directory or file | Contents | Interpretation |
|---|---|---|
| [negation-margins](negation-margins/) | [Score changes](negation-margins/margins.csv), [component wins](negation-margins/parts.csv), [overlap and interactions](negation-margins/interaction.csv) | [Exact split](../negation-margins.md) |
| [negation](negation/) | [32 verbs](negation/verbs.csv), [geometry](negation/geometry.csv), [switches](negation/causal.csv), [matched rotations](negation/rotations.csv) | [Removing polarity](../negation.md) |
| [preference](preference/) | Single-verb interventions, raw and normalized cosines, token baselines | [Preference](../preference.md) |
| [jan01](jan01/) | [French](jan01/binding/), [recipient languages](jan01/recipients/), [box controls](jan01/box-controls/), [length swaps](jan01/crossover/), [gain](jan01/gain/), [fresh vocabulary](jan01/fresh-gain/), [option orders](jan01/orders/) | [Recipient effects](../recipient-binding.md) and [order](../order-consistency.md) |
| [bridge](bridge/) | [Two-move scores](bridge/scores.csv), [two-box ages](bridge/box.csv), [single donors](bridge/common.csv) and [selected witness](bridge/witness.csv) | [Prompt study](../two-move-icl.md) and [transfer](../bridge.md) |
| [dec31](dec31/) | [Fresh transfer](dec31/holdout/), [erasure](dec31/qwen-ablation/), [two witnesses](dec31/roles/), [assignment donor](dec31/role-donor/), [alternative rules](dec31/audit-controls/), [language checks](dec31/language/) and [exact prompts](dec31/prompt-examples.md) | [Audit responses](../audit-fixes.md) and [training series](../part2-series.md) |
| [development](development/) | Early probes, exchanges and [six-age plot collection](development/apertus.pdf) | [Training curves](../development-plots.md) |
| [part2](part2/) | Position, strength and donor controls | [Localization](../part2-pilot.md) |
| [iteration](iteration/) | Transfer matrix, timing and mechanism checks | [Intervention controls](../iteration.md) |
| [prompts](prompts/) and [languages](languages/) | One-move prompt checks, placement and language screens | [Six languages](../monolingual-prompts.md) |
| [Original summary](summary.csv), [probe metrics](probe_metrics.parquet), [fit comparison](fit-comparison.json) and other files at this level | Early pilot and selectivity evidence | [Pilot](../pilot.md) and [follow-up](../selectivity.md) |

In the split-edit tables, `add` means missed → saw and `remove` means saw → missed. In [parts.csv](negation-margins/parts.csv), `parallel` is the exact removed projection, `minus_mean` the remainder, and `seeing` the complete edit. `angle_control` and `complement` form the matched random split. In [margins.csv](negation-margins/margins.csv), `retained` is a subset of `eligible`. Do not add them together.
