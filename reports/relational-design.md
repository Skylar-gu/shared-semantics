# Can a decoder identify which move the observer saw?

## Scope

An observer sees exactly one of two moves. This holds the number of positive and negative observation cues constant. An ordered cue or a change in token positions could still reveal which **event** was seen. To identify which **object** was seen, the decoder must also account for the order of the objects. To tell whether the **queried object** was seen, it needs information about the question. These comparisons are descriptive. A successful decoder need not recover a computation the model uses to answer.

## Histories and paired questions

Use seed 30 and take the first 48 two-event records of the main fit split and all 48 two-event development records. The splits have disjoint agent and object combinations. These are adaptations of the same lexical material used for development. Each retains the names, objects, colors, initial placements, mention order, last mover, letter set and option order. Rebuild both events so the same mover moves each object once. Within each mover, randomly assign the eight combinations of object order and two noninitial destinations per object three times each. The two objects can finish together.

For each history run both visibility schedules, seen then missed and missed then seen. Ask about each object separately under each schedule. A visibility comparison for a fixed question **changes both observation flags**. This screens associations with complementary cues and cannot isolate a single flag. All 48 pairs change the correct belief location for each queried event. Pooling yields 96 changed pairs from 48 histories per condition. The questions on one history and all language variants are dependent.

The [script](../experiments/relational.py) uses the existing renderer's `unrelated` question to ask about the first object because the renderer counts from the last move. Both questions address the same observer. The raw `visible` and `event_index` refer to the second move. Use `query_seen` and `queried_event` for the targeted move. The aggregate behavioral table uses `queried_event=0` for the pooled row.

- Fit on the 192 explicit monolingual prompts in each of English, French and Mandarin separately.
- Evaluate each fit on nine development conditions of 192 prompts each. Include explicit and paraphrased verbs for all three languages. The three additional explicit conditions use English stories with French questions, French stories with Mandarin questions, and Mandarin stories with English questions. Names stay in the story language. The question and options switch together.
- Retain all 2,304 prompts including model errors. No pilot, locked or OOD data enter the analysis.

## Decoder targets and controls

| Label | Value |
|---|---|
| `final_seen` | Visibility of move 2, a primitive cue |
| `final_object` | Object moved second |
| `seen_object` | Object moved in the seen event |
| `query_agent`, `query_object` | Queried observer and item, using within-world indices |
| `queried_event` | Move 1 or 2 |
| `query_seen` | Whether the observer saw that item move |
| `last` | Last observed event for the queried object, with 0 for initial knowledge |
| `physical`, `belief` | Current and believed locations, using indices in the world's sorted color set |

The main contrast compares `final_seen`, `seen_object` and `query_seen` at decoder outputs 4, 10, 16, 20, 24, 30, 36 and 44. Sample the punctuation ending move 2 before the question and the last input token after all options and chat formatting. Check that the input through the first site is identical across questions. For both questions, use the pre-question vector captured with the first question, avoiding tiny differences caused by padding and floating-point arithmetic. The second site's vectors remain question-specific. A single prediction from a common prefix is exactly 50% correct on `query_seen`, `query_object` and `queried_event` by design. A rise after the question alone cannot establish when beliefs are computed. Use `seen_object` to check binding before the question. A shared observer throughout means this design cannot test selection between competing observers.

Use the pilot's class-balanced dual linear ridge decoder with penalty 0.1. Estimate centering, scaling and class weights from each source fit alone. Compare with shuffled fit labels, a 16-dimensional Gaussian projection, majority, character and word counts, the positions of the current site and first event end, and physical recency for belief. The bag baselines stop at the relevant site and use single Han characters for Mandarin. The last observed index is 0 for half the prompts and 1 or 2 for a quarter each. Report balanced accuracy alongside raw accuracy and both-correct rates. Scoring pairs groups the two schedules for a fixed world and question. For labels such as the queried object the gold stays constant across schedules.

## Reproduction

The caller handles model loading, manifest checks and preflight. Pass the frozen model, tokenizer and run directory to `experiments.relational.run(net, tok, out, seed=30)`. The first forward uses two rows. Subsequent batches contain at most 24 prompts. Each atomic shard contains selected BF16 vectors, response scores and prompt identifiers. Resume validates prompt IDs, checksums and layout. The 5,120-dimensional checkpoint requires 377,487,360 bytes for feature values before metadata. The offline tokenizer checked every answer letter and matched prefix. The prompts span 123–173 tokens, totaling 324,228 before padding.

Run these commands from the repository root, replacing the example run directory as needed.

```bash
uv run --frozen pytest -q tests/test_relational.py
PYTHONPATH=src uv run --frozen python experiments/relational.py runs/relational
```

The analysis writes `relational-behavior.csv` and `relational-metrics.parquet`. It refuses to overwrite an existing metrics file. Retain all layers and directions. These repeated development comparisons do not open the causal transport or locked stages.

### Numerical check

In a CPU check with simulated random features, predicting twice on duplicated vectors gave a mean pre-question accuracy of 49.97% for queried visibility across activation probes. The fit has exactly opposing labels for the two questions sharing a prefix. Near ties can be resolved differently in floating-point matrix operations. The analysis now calls the decoder once per unique story prefix and joins each prediction to its two questions. Both original activation records stay in the shards. In a fresh simulated check all 2,187 pre-question results for queried visibility, object and event were exactly 50%. These are implementation checks, separate from model results.
