# Shared semantics, shared computation?

If Alice misses a move from a red box to a blue box, she should still look in red. If she sees it, she should look in blue. Can a model use information from a story in another language to change **Alice’s answer alone**, while keeping the facts and everyone else’s answers intact?

**A signal about seeing a move can transfer across languages. Whether it carries the identity of the person who saw it remains open.** In an early Qwen study, a French donor changed an English answer in 100/100 eligible trials. A fixed direction supplied with the desired sign also reproduced the choices. On a fresh panel with stricter controls, none of six language directions qualified. [Original comparison](reports/bridge.md) · [Fresh evaluation](reports/audit-fixes.md)

[Findings and limitations](context/findings-so-far.md) · [All reports](reports/README.md) · [Tables and figures](reports/evidence/README.md) · [Research notes](context/README.md) · [Reproduction guide](REPRODUCING.md)

## What happens when we remove the part shared with negation?

We compared the seeing edit with an average of 32 other verb contrasts, such as “opens” versus “does not open.” We then tested the two parts of the edit separately. Qwen’s response depended on the direction of the change.

| Part applied to the story | Missed → saw | Saw → missed |
|---|---:|---:|
| Component aligned with the 32-verb average | 1/162 | 83/168 |
| Remainder | 14/162 | 156/168 |
| Both together | **146/162** | **159/168** |

Each language contributed 56 changed pairs, tried in both directions. Counts pool English, French and Mandarin translations and include only initially correct answers. For 132 of the 146 successful switches toward “saw,” neither part worked alone. A matched random split gave the same pattern in 103 of those 146 cases. The experiment leaves open how much shared wording explains the effect.

[What happened to the other answers?](reports/negation-margins.md) · [Random controls](reports/negation.md) · [Exact counts](reports/evidence/negation-margins/parts.csv)

## Explore the other results

| Question | Finding |
|---|---|
| [When does Apertus learn the task?](reports/development-plots.md) | At the first checkpoint, a classifier could already read who saw the move. English answer pairs rose from 34/96 to 96/96, dropped to 71/96 and recovered to 94/96. |
| [Can a donor change which witness saw it?](reports/role-donor.md) | In the English Apertus test, an independent donor switched both required answers in 0/335 eligible attempts. |
| [Does the strength of the edit matter?](reports/recipient-binding.md) | On new Mandarin stories, a fixed multiplier raised local switches from 100/175 to 165/175. In 158 cases all three controls also stayed stable. |
| [Do examples help with two moves?](reports/two-move-icl.md) | Four examples raised Qwen’s English score from 21 to 63 of 85 changed pairs. Repeating the question gave no consistent gain. |

## Run the project

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). The CPU test suite requires no model weights.

```bash
uv sync --frozen
CUDA_VISIBLE_DEVICES="" uv run --frozen python -m pytest -q
```

[Reusable code](src/shared_computation/) · [Experiments](experiments/) · [Audits](scripts/) · [Tests](tests/) · [Configurations](configs/)

These studies use synthetic pilot and development stories. Independent language review is pending. The locked test and out-of-distribution sets remain sealed. Raw runs, model weights and external datasets stay outside Git.
