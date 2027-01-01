# Independent English one-move replication on Mistral NeMo

## Why this checkpoint and language?

The local `runs/nemo/independent.csv` screen gave Mistral-Nemo-Instruct-2407 182/192 explicit English observer answers, 179/192 physical answers and 86/96 complete changed observer pairs. The corresponding French and Mandarin pair counts were 43 and 49. Only English passed the original one-move screen. This motivates an English-only development replication on an independently trained model family. The pilot contributes no fit or evaluation records. No intervention is transported between checkpoints or languages.

Use the local snapshot of `mistralai/Mistral-Nemo-Instruct-2407` at revision `04d8a90549d23fc6bd7f642064003592df51e9b3`, BF16 frozen model and SDPA. Use the fast tokenizer with `fix_mistral_regex=True`, left padding and EOS padding. The CPU tokenizer verified all 1,664 prompts, 81–93 tokens each. Every option is a distinct single-token continuation. The four questions have identical token prefixes through event punctuation within each story.

## Fixed design

The candidate grid, tie breaks, split boundaries and optimization schedule were fixed before this intervention run. Use the same one-move English explicit rendering throughout. Pair reciprocal worlds with the same abstract mover and object roles and disjoint names, objects, colors and letter alphabets. Take the donor's opposite-minus-current residual contrast from its observer prompt. Add exactly the same change to the recipient observer, unrelated-object, physical and mover prompts before their questions. Ask in both directions. The observer target is the recipient's simulated counterfactual location. All three other gold answers stay fixed.

| Stage | Source and zero-based slice of one-move worlds | Worlds | Changed observer edits | Unchanged questions |
|---|---|---:|---:|---:|
| Localization | Seed 30 fit, 64–95 | 32 | 64 | 192 |
| Optimization | Seed 30 fit, 0–63 | 64 | 128 | 384 |
| Development | Seed 30 development, GHI and JKL | 56 | 112 | 336 |
| Lexical challenge | Seed 31 development, MNO and PQR | 56 | 112 | 336 |

The lexical challenge uses the [existing calibration vocabulary](../experiments/calibration.py) with new English names, objects and color terms relative to the fit. Both evaluation panels use development data. They are shared with prior Qwen development work. No test or OOD data enter this run.

**Localization.** Scan decoder block outputs 8, 16, 24 and 32 of 40 using full residual contrasts. NeMo's aligned span covers the last observation token (` see` or ` sees`), then ` this`, ` move` and punctuation merged with a newline. In missed cases the preceding *does not* stays in the recipient. This tests the information carried at the clause ending. Among eligible edits, maximize target hits that also preserve all three control predictions. Break ties by eligible target hits and then the shallower block. Eligibility requires correct unpatched recipient and both donor observer predictions. Keep the results for every candidate.

**Optimization.** At the selected block initialize one FP32 unit vector per position from the mean seen-minus-missed contrasts of the 64 optimization worlds. Learn rank one per position with the [all-control objective](selectivity.md). Minimize observer counterfactual cross-entropy plus twice the sum of KL divergences from clean control distributions over the recipient letters. Keep all fit errors. Use 32 AdamW updates at 0.001 with zero weight decay. Each update averages two eight-prompt microbatches, one world per microbatch, both directions, four questions. Verify nonzero finite basis gradients and no model gradients.

**Evaluation.** Freeze the block, learned vectors and unit scale. Report the trained projection, full contrast, identity, tokenwise norm-matched random directions and sign-reversed projection. Reuse each sham across all four questions. A joint hit requires an eligible target hit and no change to any control prediction, including pre-existing errors. Preserve all trials, both directions, unconditional rates and eligible denominators.

## Interpretation and checks

Measure clean behavior before each stage. The clean gate requires at least 75% both-correct observer pairs and 80% individual observer and physical answers. If a clean gate fails, retain measurements as diagnostics and withhold a successful replication claim. On each evaluation panel require nonempty eligible cases in both directions, at least 70% eligible target hits, at least 90% prediction preservation for **each** control, fewer than 5% unrestricted donor-letter copies and a gap of at least 30 percentage points over each sham on the same eligible cases. Both evaluation panels must pass. These are development point criteria. Shared reciprocal donors and repeated queries do not provide independent trials.

## Reproduction

Run from the repository root with the verified snapshot under `data/models/nemo`.

```bash
uv run --frozen pytest -q tests/test_nemo_causal.py
PYTHONPATH=src uv run --frozen python experiments/nemo_causal.py --out runs/nemo-causal
```

Append `--resume` for the same manifest. The [runner](../experiments/nemo_causal.py) records source hashes, checkpoint metadata and panel digests. It stores clean scores, tokenized prompts and world manifests per stage. Evaluation predictions use atomic 32-prompt shards. A completed basis with its optimization trace is reused on resume. Interrupted optimization restarts from the fixed initialization. Training uses eight prompts per forward pass, inference at most 32. The PyTorch allocator ceiling is 44 decimal GB. Each stage reports measured wall time, token throughput and peak allocated and reserved bytes, excluding initial model loading. Resuming remeasures the current invocation and recomputes clean passes.

The CPU fixture tests layer selection and joint criteria, partition and donor integrity, full optimization, shams, failed clean gates, hook cleanup and resume. Those tests use a small deterministic fixture and provide no evidence of model performance.
