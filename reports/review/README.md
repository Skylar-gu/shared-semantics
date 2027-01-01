# Independent language review

These sheets contain machine-authored examples from the development and pilot panels. No human review has been collected. Give each reader only the file for their language. Keep [the original scoring key](key.csv) and [the French scoring key](fr-key.csv) separate. The short identifier is a prefix of the SHA-256 digest of the prompt.

Ask two readers familiar with the intended written variety to work independently. For every row, choose an answer from the story, reconstruct who moved each item and who saw it, flag ambiguous words or extra inferences about the boxes, and suggest natural revisions. Record regional or orthographic preferences where relevant. Readers may mark an item unanswerable. Do not show model outputs. Compare answers and reconstructions before consulting the key. Retain all disagreements and repeat review on fresh development examples after edits.

- [French](fr.csv)
- [Simplified written Mandarin](zh.csv)
- [Kiswahili](sw.csv)
- [Hausa](ha.csv)
- [Yorùbá](yo.csv)

These review samples are intentionally small. An accepted sample cannot establish quality across all lexical combinations or tasks.

## Supplemental forms

The [Kiswahili](../evidence/dec31/language/sw-supplement.csv), [Hausa](../evidence/dec31/language/ha-supplement.csv) and [Yorùbá](../evidence/dec31/language/yo-supplement.csv) supplements cover the remaining destination colors. Send copies of the original and supplemental CSVs only. Keep the [machine audit](../african-prompt-audit.md) and its keys separate. Human review remains pending.

## French review procedure

Give each reader a separate blank copy of [fr.csv](fr.csv) and the instructions below. Withhold this page, the key and all model results. The 54 prompts come from 11 development histories with repeated contrasts. Where a sentence ends at *la boîte*, the last word is intentionally missing.

> Lisez chaque récit séparément. Si des réponses sont proposées, indiquez la lettre choisie. Si la dernière phrase est incomplète, terminez-la par la couleur qui vous paraît convenir. Vous pouvez aussi répondre « impossible à déterminer ». Précisez qui a déplacé quoi, d’où et vers où. Qui a vu le déplacement et qui en connaît le résultat ? Si le texte ne permet pas de trancher, dites pourquoi. Signalez toute ambiguïté ou tournure peu naturelle et proposez une reformulation. Précisez la variété de français que vous utilisez habituellement.

### After both readers have submitted their first pass

Discuss these questions only after preserving the independent readings.

- Do *rate ce déplacement* and *ne rate pas ce déplacement* specify visual access, presence at the event, attention, or something else? Can someone witness the action without learning its destination?
- Do *selon*, *d’après* and *pense que* ask for the same perspective? When there are two witnesses, can both be identified after their clauses exchange positions?
- Is *la boîte marquée d’un poisson* understood as a picture on the box, a fish inside, or another relationship? The pictured-box task intends a symbol. Check the same issue for all six symbols.
- Are the six color labels distinct and natural, especially *bleu marine* and *écarlate*? The form uses the corrected v2 palette. This review cannot validate historical prompts with split color labels.
- Does *cette chanson* have a clear referent in the preference control? That sentence supplies no observation information. Record any inferred link to the movement separately.

The [separate key](fr-key.csv) records the intended answer, with leading token spaces removed from color completions. A two-digit access field encodes A then B throughout, even when B is mentioned first in the observation clauses. In this example A is Eva and B is Felix. A blank access field means only a preference was stated. The key is a record of experimental intent. Retain all disagreements and possible alternatives.

Regenerate under a fresh directory with `PYTHONPATH=src:experiments uv run --frozen python -m experiments.french_review --out runs/fr-review-replay`. Check the committed forms with `uv run --frozen pytest -q tests/test_french_review.py`.

The separate [viewpoint form](fr-viewpoints.csv) adds 32 prompts from one development history. These vary four question wordings, the order of the observation clauses, who saw the move and which witness is queried. Apply the same independent review instructions. Keep the [viewpoint key](fr-viewpoints-key.csv) separate. Regenerate with `PYTHONPATH=src:experiments uv run --frozen python -m experiments.french_review --out runs/fr-viewpoints-replay --viewpoints`.
