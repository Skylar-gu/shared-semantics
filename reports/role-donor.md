# Can an English donor transfer which witness saw a move?

Apertus 8B · 15T tokens · Decoder output 7 · 31 December 2026 · Development only

**The independent donor switched both witnesses’ beliefs in 0/335 eligible attempts and 0/384 overall.** This fails the local requirement for a cross-language experiment. Even copying the recipient’s own alternative hidden states at the same ten positions switched both beliefs in only 90/335 eligible attempts. These results leave open whether better sites or a different representation could support transfer.

## What was held fixed?

Each of 96 recipient histories introduced two witnesses and a mover. One witness saw the move. For each of two predicate orders, we exchanged the witnesses' names while keeping the positive and negative predicates in place. Both answers should change. This gives **192 changed pairs per witness**, or 384 directed attempts. The mover and physical answers should stay fixed. All questions were ordinary sentence completions, with “In X’s view” for the witnesses.

We identified witnesses by their order of introduction after excluding the mover. A separate set of 96 black/yellow histories supplied one assignment direction per site. The donor pool contained 96 blue/green histories with different people and objects. The recipient stories used red/white boxes and another cast. These sets use the same underlying story structure. A fixed permutation linked donors to recipients before scoring.

For each donor we read both observation clauses in textual order, at the last token of each witness’s name and the four tokens ending each clause. We replaced the ten recipient coordinates with those of one donor prefix. Each question received exactly the same requested values. No experimenter selected a witness to edit. This tests relative assignment under fixed predicate order. Even a success could use mention order as a shortcut.

## Results

In matched batches the model answered both versions correctly on 182/192 pairs for witness A and 188/192 for B. Rebatching changed 12 of 1,536 forced choices and 13 strict correctness indicators from the earlier screen. Donor scores were 182/192 and 183/192. Both donor witnesses had to be strictly correct under both assignments, leaving 174/192 donor pairs. Individual rates require the original recipient answer to be strictly correct. Joint rates require both originals to be strictly correct. Ties fail.

| Intervention | A strict | B strict | Both strict | Both and controls stable | Both strict, all attempts |
|---|---:|---:|---:|---:|---:|
| Independent donor | 6/339 | 5/344 | 0/335 | 0/335 | 0/384 |
| Same assignment | 0/339 | 0/344 | 0/335 | 0/335 | 0/384 |
| Random direction | 1/339 | 0/344 | 0/335 | 0/335 | 0/384 |
| Own alternative, full vectors | 210/339 | 213/344 | 90/335 | 88/335 | 101/384 |

The independent donor caused four eligible B ties and no A ties. All 11 individual successes occurred when the negative clause came first and the answer changed from missed to seen. It preserved 379/384 mover and 384/384 physical choices. Same-assignment donors preserved 379/384 A and 384/384 B choices. With no joint successes for either the donor or the random intervention, all 5,000 linked bootstrap differences were zero. This supplies no evidence of a benefit.

The [independent audit](../scripts/audit_role_donor.py) parsed the English stories, checked original scores and donor assignments, verified requested coordinates across questions and recounted strict, joint and unrestricted outcomes from logits. Relative projection error on the independent donor was 0.42% after BF16 rounding. Mean edit norms were 56.43 for the donor and 56.41 for random. The full-vector diagnostic used recipient counterfactual information and a larger mean norm of 239.11. The comparison cannot isolate the effect of rank alone.

[Full counts](evidence/dec31/role-donor/summary.csv) · [Predicate order](evidence/dec31/role-donor/by-order.csv) · [Status](evidence/dec31/role-donor/status.json) · [Tests](../tests/test_role_donor.py)

With the pinned Apertus snapshot staged and `PYTHONPATH=src`, reproduce in fresh directories.

```bash
uv run --frozen python -m experiments.role_donor --out runs/role-donor-15t-v1
uv run --frozen python scripts/audit_role_donor.py runs/role-donor-15t-v1 --out reports/evidence/dec31/role-donor
```
