# What did the four-coordinate map learn?

30 December 2026 · Independent CPU audit of `runs/transport-dev` · Qwen2.5-14B-Instruct

**A nearly constant visibility contrast dominates the fitted coordinates.** Four shuffled maps kept its sign and reproduced the mapped eligible hit count to within one edit. Two shuffled maps reversed it and achieved zero hits. The sign of a small imbalance in the shuffled visibility labels predicts which happened. The development results therefore leave open a simple explanation involving a binary cue and its strength.

The [machine-readable audit](evidence/iteration/map-audit.json) contains the fit spectra, map checks, permutation distributions, held-out errors and all 36 recounted arms. The [audit script](../experiments/map_audit.py) used only existing fit and development artifacts. It performed no model inference and did not read locked or OOD data.

## Recount of the recorded interventions

I checked 16,128 predictions against the calibration prompt checksums, answer mappings, stored clean and patched logits, paired counterfactual labels and reciprocal donor IDs. I recomputed eligibility from the source language’s two clean donor answers and the recipient’s clean answer. All 36 summaries matched, including control preservation, both flip directions, unrestricted donor-code copying and the unconditioned counts. The random and shuffled map shifts matched the fitted shift norm within relative tolerance 0.000002. Each cross-language comparison uses 56 changed world pairs, 112 directional edits and 28 reciprocal donor clusters. The three intervention columns use the same eligible denominator within a row.

| Direction | Mapped hits, all | Mapped hits, eligible | Random cosine | Random hits | Shuffled visibility matches /128 | Shuffled cosine | Shuffled hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| EN → FR | 111/112 | 102/103 | +0.4065 | 0/103 | 56 | −0.9996 | 0/103 |
| EN → ZH | 90/112 | 84/105 | +0.4941 | 57/105 | 66 | +0.9945 | 83/105 |
| FR → EN | 110/112 | 98/100 | −0.4396 | 0/100 | 72 | +0.9991 | 99/100 |
| FR → ZH | 107/112 | 95/99 | +0.5469 | 45/99 | 60 | −0.9987 | 0/99 |
| ZH → EN | 88/112 | 81/104 | −0.3091 | 0/104 | 72 | +0.9998 | 81/104 |
| ZH → FR | 111/112 | 100/101 | −0.7801 | 0/101 | 66 | +0.9837 | 99/101 |

The cosine compares the mapped mean seen-minus-missed vector with the target mean, in the four local coordinates before applying the recipient scale. Every fitted map has cosine above 0.9999999. The one random draw per direction shows that a positive sign alone need not produce a large effect. The norm, alignment and target sensitivity can matter. No inference about untested random maps follows from those six outcomes. The unrelated object control was preserved on 104–107/112 mapped edits per direction. The English-basis native control failed its within-language gate in French and Mandarin, so the native comparison cannot establish that the map repaired a coordinate mismatch.

## Concentration and permutation controls

The alignment fit uses 64 one-move fit histories after the 64 basis-fit histories. Each contributes an unseen row followed by a seen row. The four coordinates come from the final visibility subtoken, demonstrative, movement noun and punctuation after separate language-specific interventions were learned under supervision. The French noun’s two subtoken projections are summed and divided by √2. These results concern this projection of one explicit template. They do not measure the dimensionality of the entire residual stream.

| Fit statistic | English | French | Mandarin |
|---|---:|---:|---:|
| First component, centered rows | 99.9003% | 99.8710% | 99.9523% |
| First component, uncentered contrasts | 99.9822% | 99.9860% | 99.9799% |
| Contrast energy explained by its mean | 99.9674% | 99.9770% | 99.9678% |
| Norm of mean contrast | 65.82 | 76.58 | 62.36 |
| First component after subtracting the mean contrast | 47.0% | 46.9% | 70.9% |

Component shares are squared singular values divided by their sum. The constant-vector share is the squared norm of the mean difference divided by the mean squared norm of the differences. There is structure in the small residual. A tiny component can matter downstream, so a concentration statistic alone cannot settle the causal question.

I reproduced the stored permutations and random orthogonal matrices at seed 30. A separate float64 SVD refit reproduced the fitted and shuffled root mean square errors to within 0.00001. The largest entrywise difference between a float64 refit and an archived float32 map was 0.00124 or less. The leading singular direction accounts for over 99.99999% of squared cross-covariance in all three pairs.

I then simulated three **geometric** controls, 10,000 draws per ordered direction and control, using NumPy seed 30. None of these draws was scored by the language model. The cutoffs summarize the distribution after inspection.

| Null transformation | Cosine ≥ +0.95 across directions | Cosine ≤ −0.95 across directions |
|---|---:|---:|
| Shuffle all 128 target rows and refit | 41.80–43.68% | 41.66–43.60% |
| Shuffle 64 target histories, preserving each pair’s visibility order, and refit | 100% | 0% |
| Uniform random orthogonal 4 × 4 matrix | 0.54–0.77% | 0.60–0.72% |

Under an unrestricted row shuffle, 64 of 128 matches is balanced. More matches create a positive correlation between source and target visibility, fewer create a negative one. A dominant binary contrast gives this correlation substantial influence over the orthogonal fit. Among 60,000 row permutations, 51,542 had an imbalance and **all 51,542** yielded the predicted cosine sign. The remaining 8,458 were tied. Every one of the 60,000 history permutations preserving visibility yielded cosine at least +0.99 despite removing systematic identity matching. These frequencies describe the recorded coordinate matrices. They are neither independent model replications nor estimates of intervention success.

## Does the mapping predict differences between histories?

I split the 64 alignment-fit worlds into eight consecutive folds of eight, keeping each reciprocal pair and both visibility states together. For each fold I refit the centered row map on 56 worlds. I compared its predictions of held-out target contrasts with a fixed vector along the training target mean, scaled to the **average source contrast norm** on the training fold. Both predictions use the seen-minus-missed orientation. The control needs no held-out donor activation. The errors below are root mean square per coordinate, before applying the recipient strength. This is cross-validation within map-fit data, with no development or locked predictions in the fit.

| Direction | Mapped error | Fixed vector error | R² for transferring deviations |
|---|---:|---:|---:|
| EN → FR | 5.425 | 5.407 | −0.485 |
| EN → ZH | 1.888 | 1.820 | −0.847 |
| FR → EN | 5.425 | 5.414 | −0.410 |
| FR → ZH | 7.139 | 7.132 | −0.473 |
| ZH → EN | 1.888 | 1.826 | −0.626 |
| ZH → FR | 7.139 | 7.128 | −0.366 |

The minimum cosine of any held-out mapped contrast to the corresponding training target mean exceeded 0.99967. For the last column I removed the source and target training mean contrasts before applying the fitted rotation. R² compares squared error against always predicting zero deviation from the target training mean. All six values were negative. The tested rotation provided no held-out improvement when transferring these deviations. This test does not exclude other mappings or responses to small components. Whether a fixed signed control matches actual recipient answers requires a separate causal comparison on the same eligible rows.

## Reproduce

From the repository root with the archived runs available, execute the following. Three CPU tests check a richer synthetic rotation, the binary sign confound and the fit-ID guard.

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --frozen python experiments/map_audit.py
uv run --frozen pytest -q tests/test_map_audit.py
```
