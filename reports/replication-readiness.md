# Independent audit and replication readiness

30 December 2026 · CPU verification of archived Qwen runs and model files

**The original experiments support a simple monolingual target effect.** The same intervention does not pass all three languages’ control criteria. In the archived two-event test none of the six language-by-event cells passes the clean-pair requirement. This audit covers the named historical runs only. It contains no new model predictions and uses no locked or OOD data.

## Recount from raw records

The two archive digests matched the [independent audit](independent-audit.md). On the original two-move explicit color task, 85 of 96 pairs changed the observer answer. Both answers were correct for **21/85 English, 48/85 French and 24/85 Mandarin** changed pairs. Counting all pairs gives 29/96, 56/96 and 33/96. The other 11 pairs cannot measure a successful change. On the newer coded pilot, all 96 pairs changed the observer answer. I verified 9,216 distinct render IDs in `runs/pilot/behavior.csv`, with mean out-of-code mass 0.00343%.

| Explicit coded task | English | French | Mandarin |
|---|---:|---:|---:|
| Pilot observer correct | 185/192 | 189/192 | 186/192 |
| Pilot observer both correct | 89/96 | 93/96 | 90/96 |
| Pilot physical correct | 192/192 | 192/192 | 192/192 |
| Pilot direct visibility both correct | 35/96 | 57/96 | 14/96 |
| One-move development observer both correct | 50/56 | 52/56 | 51/56 |
| Trained intervention, eligible target hits | 94/96 | 99/100 | 92/99 |
| Trained intervention, all changed directions | 110/112 | 111/112 | 103/112 |
| Equal-norm random, eligible target hits | 0/96 | 0/100 | 0/99 |
| Reversed shift, eligible target hits | 0/96 | 0/100 | 1/99 |
| Unrelated prediction preserved | 106/112 | 104/112 | 96/112 |
| Two-event development, first event both correct | 14/48 | 17/48 | 15/48 |
| Two-event development, second event both correct | 32/48 | 21/48 | 23/48 |

The one-move intervention rows are from `runs/protected/{en,fr,zh}/eval`. I checked reciprocal donor IDs, disjoint agent, object, location and code sets, opposite-visibility gold labels, unique query keys and the donor eligibility rule directly in the saved shards. Each language has 56 changed world pairs with both directions scored. Eligibility requires the recipient’s original answer and both donor answers correct. All 112 physical and 112 mover predictions per language stayed fixed. With the same basis on alternate wording the eligible hits were 19/100, 79/100 and 23/96. These denominators use all eligible alternate prompts. The [selectivity report](selectivity.md) also gives the intersection across wordings. Two-event results use `runs/binding` with 48 changed pairs per index, evaluated on the same histories. They used the earlier fit.

## Where the trained edit affects another belief

The [earlier audit](specificity-audit.md) examined full residual contrasts. Here the post hoc breakdown uses the **trained all-control** projection. The grouping variable is whether the moved object’s physical destination equals the stationary object's starting location. Each of the 29 shared-destination and 27 separate-destination worlds contributes both directions. The predictions are clustered by the 28 reciprocal donor pairs.

| Unrelated question | English | French | Mandarin |
|---|---:|---:|---:|
| Preserved, shared destination | 52/58 | 50/58 | 45/58 |
| Preserved, separate destinations | 54/54 | 54/54 | 51/54 |
| Overall preservation, descriptive 95% interval | 89.3–98.2% | 88.4–96.4% | 78.6–92.0% |
| Correct → wrong / wrong → correct | 1 / 5 | 3 / 5 | 15 / 1 |
| Changed predictions matching clean opposite-visibility text | 5/6 | 6/8 | 8/16 |

For each row, compare `pred` with `clean`, then with `clean` at the opposite visibility in the same world and query. Use `eval_worlds.json` for starting locations and the event's destination. For intervals, sort the unique ordered pairs formed by sorting the two reciprocal world IDs, draw 5,000 samples of 28 pairs with replacement with NumPy `default_rng(30).integers(28, size=(5000, 28))`, and take the 2.5th and 97.5th percentiles of preserved fractions. All four direction-by-recipient outcomes stay together. The point criterion requires at least 101/112 on **each** control. The intervals reflect sampling variation within these development records. They do not account for adaptive selection.

Twelve of the 15 Mandarin regressions occurred with shared destinations. A contrast can reproduce errors made after changing the text, but that accounts for only half the Mandarin changes. Keep both destination strata in future evaluations. Excluding shared boxes would select the easier cases after seeing outcomes. The pilot also lacks independent language review. Neither a shared visibility decoder nor a successful single edit can resolve whether a model tracks who saw which event.

To repeat the core counts from the raw records, use the repository environment.

```bash
uv run --frozen python scripts/audit_prior.py /workspace/multilingual-develop-interp-results/2026-12-30_behaviour_pilot
uv run --frozen python scripts/audit_specificity.py runs/within
PYTHONPATH=src uv run --frozen python scripts/transfer_checks.py runs/protected eval paraphrase
PYTHONPATH=src uv run --frozen python scripts/transfer_checks.py runs/binding event1 event2
```

## Model provenance and tokenizer preflight

- I compared the installed Qwen files directly with the [pinned repository metadata](https://huggingface.co/api/models/Qwen/Qwen2.5-14B-Instruct/revision/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8?blobs=true). The eight weight SHA-256 digests and the installed tokenizer, configuration, model card, license and index files matched. Only the repository's Git attributes file was absent.
- [Mistral NeMo Instruct 2407](https://huggingface.co/mistralai/Mistral-Nemo-Instruct-2407/tree/04d8a90549d23fc6bd7f642064003592df51e9b3) is a separately trained, instruction-tuned 12B-class model. [Mistral and NVIDIA](https://mistral.ai/news/mistral-nemo/) identify English, French and Chinese among the target languages and describe the Tekken tokenizer and Apache 2.0 release. These properties motivate a behavioral screen at comparable scale. Task competence needs direct evaluation.
- `uv run --frozen python experiments/download_nemo.py` downloads or verifies the Linux snapshot under `data/models/nemo`. All five BF16 Transformers shards (24,495,607,104 bytes together) passed the [pinned SHA-256 checks](https://huggingface.co/api/models/mistralai/Mistral-Nemo-Instruct-2407/revision/04d8a90549d23fc6bd7f642064003592df51e9b3?blobs=true). Nine supporting files passed Git blob checks. The card contains the license designation. The manifest is `snapshot.json`. The loader needs only the Transformers files. The duplicate consolidated weight file was omitted. An initial transfer stopped when filesystem preallocation temporarily reduced free space to 6.8 GB. Releasing unused blocks beyond the saved file lengths and reserving exact sizes allowed the transfer to resume. After verification the repository volume had 14.84 GB free. Recheck before adding caches.
- With Transformers’ fast tokenizer, `fix_mistral_regex=True`, left padding and EOS as the missing pad token (ID 2), `score.encode` accepted all 9,216 archived prompts at limit 512. Token lengths were 75–131. The six codes A–F had IDs 1065–1070. For the 1,152 observer prompts, counting from the final visibility subtoken through punctuation inclusive gives widths **4, 4, 5** in English, French and Mandarin on both templates. Qwen's corresponding explicit widths are 4, 5, 4. NeMo has 40 decoder blocks. Locate sites anew and verify no-op parity before intervention. Using the same token index or block number across models would not establish semantic correspondence.

## Developmental feasibility

I checked the public release metadata for both lineages. I additionally staged the final Apertus pretraining checkpoint for a pilot-only behavioral screen. The repository disk lacks room for a third local checkpoint with adequate headroom, so the Apertus snapshot uses temporary shared memory. The earlier checkpoints and Copy First weights were not downloaded.

| Lineage | Final pretraining candidate | Earlier candidate | Evidence and constraints |
|---|---|---|---|
| [Apertus 8B 2509](https://huggingface.co/swiss-ai/Apertus-8B-2509) | [15T tokens](https://huggingface.co/swiss-ai/Apertus-8B-2509/tree/96982d7c559fab9c2b19b6934ad28499c5c341e9) | [11.852T tokens](https://huggingface.co/swiss-ai/Apertus-8B-2509/tree/19e6dfe8660c0aa1a5494e93b1cab48ec6a07c1a) | The [branch inventory](https://huggingface.co/api/models/swiss-ai/Apertus-8B-2509/refs) has 44 token-labelled pretraining checkpoints and 27 separate context-extension checkpoints. The two linked pretraining snapshots share config and tokenizer digests. The main branch has a different config and first weight shard. Separate the phases. Apache 2.0, with a published [usage policy](https://huggingface.co/swiss-ai/Apertus-8B-2509/blob/3162c99675aa588097cecd4a24b9aa1f712af477/USAGE_POLICY.md). |
| [Copy First, Translate Later 1.67B](https://huggingface.co/mainlp/copy-first-translate-later) | [Step 100000](https://huggingface.co/mainlp/copy-first-translate-later/tree/38a4eb5dd6ed08f5b2c2ff32266dde13bfdd8c45) | [Step 75000](https://huggingface.co/mainlp/copy-first-translate-later/tree/ed706f5ce6dd7f66d2a0a3bee78209f740149ee2) | The [branch inventory](https://huggingface.co/api/models/mainlp/copy-first-translate-later/refs) has 200 checkpoints every 500 steps. Main lacks weights. Both linked branches share the tokenizer and config, with different 6.68 GB weight files. EN/FR/ZH are listed among the nine languages. The release carries CC BY-NC 4.0, so check the intended use before acquisition. |

For a base checkpoint, fix a completion protocol and test code compliance before interpreting forced-choice answers. Evaluate the final base first. Require clean and within-language gates at multiple points in one pretraining lineage before expanding to a token-spaced trajectory. A release schedule alone provides no evidence about when the task emerges.


## Apertus base-model completion protocol

The [pinned 15T branch](https://huggingface.co/api/models/swiss-ai/Apertus-8B-2509/revision/96982d7c559fab9c2b19b6934ad28499c5c341e9?blobs=true) has no model card of its own. I checked the license designation on the same repository's [pinned main card](https://huggingface.co/swiss-ai/Apertus-8B-2509/blob/3162c99675aa588097cecd4a24b9aa1f712af477/README.md). The four BF16 files total 16,106,726,816 bytes. Their SHA-256 values and the other six file digests matched. The first file reservation needed empty shard files created before Linux could reserve space. With that adjustment, staging left 45.88 GB free on `/dev/shm`. The transient snapshot is in `/dev/shm/shared-semantics-apertus-15t`. Rerun the stage command after a restart.

The primary zero-shot screen uses explicit pilot stories and a localized answer cue. The sensitivity condition prepends a matched missed-then-seen pair of observer examples about a stamp moving from a silver to a gold box. Only the visibility wording and gold letter change between examples. Both query types get the same prefix. The demonstrations use other names and G/H/I codes, disjoint from the A–F evaluation codes. The different object count, ordering and demonstration format may influence results. All 96 pilot observer pairs per language and condition change the answer. All 96 physical pairs preserve it. Passing requires 154/192 on each query and 72/96 observer pairs per language.

The base prompt consists of one BOS followed by the raw completion text. The 2,304 tokenized prompts exactly matched the tokenizer's ordinary encoding, ranging from 82 to 302 tokens. A leading space plus one letter was always a distinct one-token continuation. In A–F order, the IDs are 1349, 1398, 1359, 1407, 1436 and 1439. All four CPU tests passed, including the optional staged-tokenizer check. Transformers warns that the checkpoint sets the original RoPE context to 8,192 and maximum context to 4,096. I left the supplied configuration unchanged. The CPU check covers tokenization only.

```bash
export PYTHONPATH=src
uv run --frozen python -m experiments.apertus stage
uv run --frozen python -m experiments.apertus validate
uv run --frozen pytest -q tests/test_apertus.py
uv run --frozen python -m experiments.apertus run --out runs/apertus-15t-repeat
```

The last command needs an available GPU. Use a fresh output directory for each new run. The runner records forced-choice scores, unrestricted top-token correctness, outside-code probability, per-prompt predictions, paired counts, environment, hashes and gate outcomes. Completion behavior can motivate further testing of the lineage only after checking whether low forced-choice scores coincide with poor code compliance.
