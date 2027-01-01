# Does a visibility edit change the wrong object in French?

Qwen2.5-14B-Instruct · 1 January 2027 · Exploratory development study

[The 15 original examples](french-15.md) · [Earlier qualification result](audit-fixes.md#a-fresh-one-witness-test-with-no-english-system-message) · [Design decisions](../context/experimental-decisions.md#2027-01-01--french-control-changes-under-independent-manipulations)

**The same French questions tend to fail across donor languages. Which questions fail depends strongly on whether the objects end up together.** On 212 prompts at least one of the three donors changed the answer about the stationary object. All three produced the same change on 196 (92.5%). A fixed signed vector reproduced 195 of those 196 changes. Donor agreement therefore supports compatibility of the visibility signal. The experiment leaves open whether the languages share the computation that connects the signal to an object and a person.

## What varied?

In story 075, Lydia moves a marble from the tree box into the bird box. A whistle stays in the bird box throughout. Whether Pascal saw the marble move should affect his answer about the marble. It should leave his answer about the whistle unchanged.

We started with all 48 French validation layouts, including the 38 that had no changed control answer in the original run. We crossed four binary changes within each layout. For 075 the alternatives were a pearl instead of the marble, a seashell instead of the whistle, Théo instead of Pascal and the empty fish box instead of the occupied bird box. Each change was tested alone and in all combinations. Initial locations, mover, mention order, options, question type and each assigned donor remained fixed. Both versions of the visibility clause were scored. Each prompt asked one question.

The resulting 768 visibility pairs represent repeated variations on 48 layouts. They supply 1,536 directed edits per arm. Correct answers change on all 768 moved-object pairs and zero stationary-object pairs. The foreground analysis concerns the unintended change in the stationary-object answer, regardless of earlier accuracy. An answer change means the selected letter changed. A strict loss means a formerly correct answer no longer outranks both alternatives. These differ when the best scores tie.

## Which changes mattered?

Each row compares 768 matched prompts before and after a single change, holding the other three factors and actual visibility fixed. Counts are answers about the stationary object that changed under the **French donor**. Appearance and disappearance count changes unique to one side. Intervals use 5,000 resamples of the 48 original layouts, retaining all variants together. They are descriptive and unadjusted for multiple comparisons.

| Factor | Before /768 | After /768 | Appeared | Disappeared | Difference in percentage points, 95% interval |
|---|---:|---:|---:|---:|---:|
| Empty → occupied destination | 40 | 161 | 155 | 34 | +15.8 [7.8, 24.1] |
| Replace moved object | 97 | 104 | 59 | 52 | +0.9 [−3.3, 5.0] |
| Replace stationary object | 115 | 86 | 43 | 72 | −3.8 [−7.9, 0.3] |
| Replace observer name | 92 | 109 | 48 | 31 | +2.2 [0.1, 4.4] |

The occupied destination raised the change rate from 5.2% to 21.0%. The same pattern occurred for English (44 → 164) and Mandarin (41 → 161). Among the French donor's 64 strict losses with an occupied destination, 63 selected the moved object's starting box. The localized error is consistent with confusing the two objects. The data also fit a shortcut in which a question retrieves the starting box associated with the only movement.

Names and objects affected individual answers more than the overall rates suggest. Replacing the moved object made 59 changes appear and 52 disappear. Among the original 15 cases, the French donor reproduced the exact earlier before-and-after letters in 9 after replacing the moved object, 2 after replacing the stationary object, 8 after renaming the observer and 1 after switching occupancy. These selected cases overstate how often an effect disappears in the full panel.

## What was already happening without any edit?

Reversing only the visibility clause changed the unedited stationary-object choice on 90/384 pairs with an occupied destination and 22/384 with an empty one. The unedited stationary-object answer was strictly correct on 508/768 occupied and 732/768 empty trials. Of the 196 changes common to all donors, **155 landed on the model's unedited answer to the opposite wording**. The strong overlap effect therefore also occurs during ordinary reading.

In a post hoc comparison restricted to pairs where both original stationary-object answers were strictly correct, French edits changed 22/1,132 answers (1.9%). The counts were 12/422 for occupied and 10/710 for empty destinations. This selects easier cases. It does not establish that the editing procedure is selective across the full set.

## How closely did the interventions agree?

| Intervention | Control changes /1,536 | Strict losses | Strict repairs | Intended switches /858 eligible |
|---|---:|---:|---:|---:|
| English donor | 208 | 88 | 115 | 719 |
| French donor | 201 | 85 | 111 | 702 |
| Mandarin donor | 202 | 85 | 113 | 714 |
| Fixed signed vector | 213 | 90 | 116 | 727 |
| French donor with unchanged visibility | 13 | 2 | 6 | 1 |
| Matched random edit | 29 | 9 | 17 | 5 |

The eligible subset for the intended question requires a strictly correct original recipient answer and both donor visibility versions correct in each of the three source languages. The unedited recipient got both moved-object answers right on 588/768 pairs, including only 232/384 occupied pairs. On all attempts, strict counterfactual answers numbered 1,317, 1,291 and 1,309 out of 1,536 for English, French and Mandarin donors. A correct counterfactual answer can include an initially wrong choice. These diagnostics do not change the earlier qualification result.

The donors agreed on 1,520/1,536 control letters including unchanged answers. The three correct-answer margins were identical on only 74/1,536. Excluding any top tie in the clean answer, three donor arms or fixed arm left 1,516 cases. Eleven still disagreed, with 189 common changes out of 200 changes by any donor. On the 1,440 new directed prompts alone, 181 of 197 changes were common. All 15 earlier donor changes replayed exactly. In the 96 original control prompts one additional fixed-vector prediction changed due to a tie in 094 missed. One original unedited moved-object prediction also changed, in 085 missed. These small differences warrant care near the decision boundary.

[Overall and subgroup counts](evidence/jan01/binding/summary.csv) · [16 combinations](evidence/jan01/binding/cells.csv) · [Paired differences](evidence/jan01/binding/effects.csv) · [Individual choices and margins](evidence/jan01/binding/cases.csv) · [Independent recount](evidence/jan01/binding/audit.txt) · [Input hashes](evidence/jan01/binding/hashes.json)

## What happens to the same story?

In 075, Pascal's answer about the whistle should always be **V, bird**. The other answer Qwen gives is **X, tree**, where the marble started. Each arrow shows the unedited choice followed by the edited choice. The three donor languages and the fixed signed vector agreed in every cell below.

| Single change in 075 | Pascal missed the move | Pascal saw the move |
|---|---|---|
| Original | X → V | V → X |
| Marble becomes a pearl | X → V | V → X |
| Whistle becomes a seashell | X → X | X → X |
| Pascal becomes Théo | X → V | V → X |
| Marble goes to the empty fish box | V → V | V → V |

Two changes suppress the side effect for opposite reasons. The seashell version starts wrong and stays wrong. With the empty destination the answer starts right and stays right. A stable choice alone cannot distinguish them.

In **058**, Pauline moves a comb from the moon box into the star box containing a cork. Julien misses the move. Asked about the cork, Qwen initially chooses the correct star box. All three donors change that answer to the moon box. Replacing only *le peigne* with *le bouton* leaves the English edit making that mistake, while French and Mandarin keep the correct star. The correct answer's margin after editing is −0.25, +1.50 and +0.50 respectively. These are different decisions without a tie. The fixed vector also selects the moon box.

![Original cases and one-factor changes](evidence/jan01/binding/changes.png)

[All 96 starting cases and their matched contrasts](evidence/jan01/binding/single_changes.csv) · [Full French texts of the 15 original changes](french-15.md#exact-french-prompts)

## Intervention and controls

We kept the A100 host, Qwen revision, system-free wrapper, block 20, four directions fitted from English and Mandarin, and the original donor values. Each recipient received the opposite observation state from the assigned English, French or Mandarin donor. A separate control added or subtracted the fixed mean contrast with the desired sign supplied. Other controls used the same observation state from a French donor and a random edit of matched length per position. Both questions received the same edit. The original clean prompt with only the visibility clause reversed gives a comparison with an ordinary language change.

This is a diagnostic of the earlier failure. The original study also asked about the mover and physical location. Here we retained only the two observer questions. The 192 original prompts were rescored in the new batches as a check on numerical sensitivity. Changing the observer's name keeps the same role and the same mover. It cannot establish that the model assigns observations to distinct witnesses in a multi-witness story. Swapping the destination changes which box label appears in the movement sentence. Name and noun substitutions use fixed words, so they also change tokenization. No fluent-speaker approval or locked test is implied.

## Reproduction

Use the parent A100 run with its archived projections and the same verified model snapshot. Choose fresh output locations. The audit reconstructs the factorial stories from the archived text, checks the requested edits, verifies JSON against parquet, and independently counts the answer changes.

```bash
export PYTHONPATH=src:. QWEN_PATH=/root/models/Qwen2.5-14B-Instruct HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2
uv run --frozen python experiments/french_binding.py --cpu-check --out runs/french-binding-replay
uv run --frozen python experiments/french_binding.py --out runs/french-binding-replay
uv run --frozen python scripts/audit_binding_raw.py runs/french-binding-replay
uv run --frozen python scripts/french_binding_report.py runs/french-binding-replay --out runs/french-binding-analysis-replay
uv run --frozen python scripts/plot_french_changes.py runs/french-binding-analysis-replay/single_changes.csv --out runs/french-binding-analysis-replay/changes.png
uv run --frozen python -m pytest -q tests/test_french_binding.py tests/test_binding_raw.py tests/test_binding_report.py
```
