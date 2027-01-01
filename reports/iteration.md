# What made the intervention work?

These development experiments follow [the queue](queue-results.md) and [the independent map audit](map-audit.md). They use Qwen2.5-14B-Instruct except for the NeMo replication. The [pretraining study](development.md) uses different models, text and interventions.

## A signed control reproduces the mapped results

![Observer accuracy on eligible interventions](evidence/iteration/transport.png)

The English basis produced 91/106 successful eligible changes in English, 40/97 in French and 24/103 in Mandarin within each language. Failure of the latter two comparisons precludes attributing a native cross-language deficit to translation. Language-specific bases gave stronger effects. The independent audit found that almost all the projected contrast energy was in one mean direction. Four of the six shuffled maps worked about as well as fitted ones and two reversed the sign.

I replaced the map with the mean seen-minus-missed direction of the recipient language from the independent 64-world map fit. I supplied the requested sign and matched the source language’s average projected length. No individual donor state was supplied. Across six directions this reproduced **663 of 672** mapped observer choices. On the original eligible mask it got 567/612 right against 560/612 with the map. The map gained one answer and lost eight. Across all edits it got 624/672 right against 617/672 with the map. The control preserved 672/672 mover answers, 672/672 physical answers and 630/672 unrelated answers.

With only the recipient’s length the control agreed on 621/672 choices. Using individual donor lengths raised agreement to 668/672. Reversing the fixed direction yielded zero eligible hits. The sign was supplied by the experimenter. This test asks how much the specific donor contributes once the sign is available. It cannot show how a model would extract the sign from a new story. The six directions reuse 56 histories. [Per-direction comparisons](evidence/iteration/signed-controls.csv) use 28 reciprocal donor clusters for paired uncertainty. See also [the full transport matrix](evidence/iteration/transport_summary.csv).

## Destination information depends on intervention depth

The [timing experiment](evidence/iteration/timing.csv) kept the visibility edit at decoder output 20 and moved the destination edit from output 20 to 4 or 12. Each language contributes 24 histories in both directions. The observer grid requires correctness under the original story, visibility alone, destination alone and both edits. The full grid also requires all three control questions to follow the simulator.

| Language | Correct physical after destination, 20 → 4 | Correct mover, 20 → 4 | Observer grid, 20 → 12 → 4 | Full grid, 20 → 12 → 4 |
|---|---:|---:|---:|---:|
| English | 17 → 48 | 3 → 48 | 5 → 42 → 42 | 0 → 27 → 26 |
| French | 21 → 48 | 18 → 48 | 13 → 41 → 44 | 6 → 23 → 25 |
| Mandarin | 31 → 48 | 27 → 48 | 9 → 25 → 25 | 3 → 11 → 10 |

Each count is out of 48 dependent trials. At block 12 physical and mover correctness also reached 48/48 in every language. Using random early destination shifts with the true visibility edit gave at most one complete observer grid per language and depth. The alternative destination came from the recipient's own modified story. Changing the edit site also changes how much computation occurs before the visibility edit. This result identifies a sensitivity to insertion depth within one checkpoint. A disjoint-donor compositional test remains open.

## Kiswahili and independent replication

| Story → question | Both observer answers /96 | Physical /192 |
|---|---:|---:|
| English → English | 89 | 192 |
| Kiswahili → Kiswahili | 62 | 183 |
| English → Kiswahili | 31 | 148 |
| Kiswahili → English | 37 | 159 |

All cells retained an English final response reminder. Switching languages reduced performance even on physical questions, so a change of question language did not isolate the source of the difficulty. Kiswahili remains below the 72-pair criterion and independent language review is pending. See [all four questions](evidence/iteration/kiswahili-cross.csv) and [paired differences](evidence/iteration/kiswahili-cross-effects.json).

The [NeMo English replication](evidence/iteration/nemo-causal.json) picked block 8 on 32 localization histories separate from 64 basis-fit histories. The trained edit achieved 77/80 eligible changes, preserving 102/112 mover, 106/112 physical and 109/112 unrelated answers. The fresh panel yielded 78/84 eligible hits, against 0, 1 and 0 for identity, random and reversed controls. Mover stability was 99/112, below the required 101. Physical and unrelated stability were each 104/112. The replication gate remains closed.

No locked, OOD or human-reviewed evaluation is claimed. [Reproduction commands](../REPRODUCING.md#developmental-and-intervention-follow-ups) use the saved development inputs.
