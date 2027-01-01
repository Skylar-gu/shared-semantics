# Can an English decoder recover the observer’s belief before a question?

The collaborator’s proposed episodes hold the object’s path fixed while changing who saw the transfer. The [CPU analysis](../experiments/proposal_probes.py) takes the activation at the story’s final punctuation, before any question or answer options. It fits separately at each recorded decoder layer. Run the same analysis independently at each checkpoint. Retain the full layer profile.

## Fit and development episodes

Use four agents per split, with no identity shared across splits. Six unordered agent pairs × two mover choices × four objects × two destination colors give 96 histories. Each has a missed and a seen version, for 192 stories per language and wording. Fit on explicit English only. Freeze the decoder and evaluate new histories in English, French and Mandarin. If paraphrases are present, evaluate them on the same development histories in all three languages. The two colors and four object types recur across splits. Generalization here is to new people and combinations.

The reader checks consistent BF16 feature shapes and layer lists, unique rendering IDs, split membership, disjoint world IDs, names by identity ID and story strings, and all 96 combinations per condition. Across translations and wordings, the same history must retain its ordered pair of identities, mover, object and physical destination. The observer’s label must equal the destination when seen and the opposite color otherwise. These checks rely on the supplied identity and story annotations. Independent language review remains necessary.

| Target | Classes | Changed pairs /96 |
|---|---:|---:|
| Observer’s believed location | Red or white | 96 |
| Whether the observer saw the move | Missed or seen | 96 |
| Physical destination | Red or white | 0 |
| Object identity | Four fixed object indices | 0 |
| Mover within the agent pair | First or second agent | 0 |

## Readout and controls

For each layer subtract the English fit mean and divide by the root mean squared centered vector norm estimated on those fit rows. Fit a linear ridge decoder with penalty 0.1 to one-hot class indicators using a float64 dual solve. Every class within each target has the same number of fit examples. Solving all columns together yields independent fits with a shared kernel. Predict by the largest output for each target, breaking ties in favor of the smaller index. Neither the other targets nor the unpatched model’s answers enter the features.

For each layer include a shuffled-label fit and a fit after a 16-dimensional Gaussian projection. Use seed 30, one shared permutation of the 192 sorted fit rows, and a fresh projection per layer. Separate baselines use the majority class, story token count, character counts and word counts. Fit vocabularies on English only, so words absent from that vocabulary contribute zero. Word tokenization counts individual Han characters and alphabetic words elsewhere. For belief also compare always choosing the actual destination. That rule scores 50% per story and 0/96 both-correct pairs by construction.

Each score uses all 192 development rows of its condition, including stories the model answers incorrectly. Balanced accuracy averages recall over classes. Both-correct accuracy requires both visibility states correct for the same world. Report this separately for changing labels and fixed controls. Renderings and layers share histories. A peak in a layer scan is descriptive. A successful visibility decoder could read a lexical cue, and the two-box belief can be computed from destination and visibility alone. These scores cannot establish a causal role, interchangeability, or when either ability appears in training.

## Reproduction

After activation capture, run the following from the repository root with the desired run directory.

```bash
PYTHONPATH=src uv run --frozen python experiments/proposal_probes.py runs/proposal-apertus
uv run --frozen pytest -q tests/test_proposal_probes.py
```

The script reads `activations/*.pt` on CPU and refuses to replace existing outputs. `probe_metrics.parquet` contains per-language results, methods, layers, fit counts, accuracy, balanced accuracy and pair counts. `probe_table.csv` places language columns side by side, with rates as fractions and `n_both_correct` out of `n_worlds`. A layer value of −1 denotes a baseline independent of activations. The synthetic tests include pairs split across shards, a reversed French feature coordinate, and an independent primal ridge calculation for the shuffled control.
