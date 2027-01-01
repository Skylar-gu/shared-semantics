# Unmapped visibility directions

Qwen2.5-14B-Instruct, block 20. Each world contributes one seen-minus-missed difference. The observer answer changes in 64/64 fit and 96/96 pilot pairs per language and template. Fit uses the stored normalized mean before optimization. Pilot uses raw hidden states. No cross-language map enters either estimate.

| Event punctuation | EN–FR | EN–ZH | FR–ZH |
|---|---:|---:|---:|
| Fit explicit | .810 | .814 | .801 |
| Pilot explicit | .811 | .813 | .803 |
| Pilot paraphrase | .565 | .822 | .531 |

The four observer identities occur 16, 20, 12 and 16 times in fit and 24 times each in pilot. Gender is unannotated. Explicit fit cosines range from .389 to .702 at the visibility phrase itself. In the paraphrase only French keeps explicit negation. Shared polarity or wording could contribute to the event-end alignment. Cosine does not measure causal transfer.

Run `OMP_NUM_THREADS=1 uv run --frozen python experiments/visibility_cosines.py` with a fresh output directory. The script preserves existing runs. Full results are in `runs/visibility-cosines-v1/cosines.csv`.
