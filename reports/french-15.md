# The 15 French answers that changed

[Original study](audit-fixes.md#a-fresh-one-witness-test-with-no-english-system-message) · [All 15 prompts, choices and margins](evidence/jan01/french-15.csv) · [Independent recount](../scripts/audit_french_15.py)

In the original A100 validation run, Qwen2.5-14B-Instruct read 48 French histories with two visibility versions each. One object moves. The question here asks where the observer believes the **other, stationary object** is. Its answer should stay fixed even when the observer’s access to the move changes. There are 48 changed pairs for the moved-object question and zero changed gold answers for this control.

**The edit changed 15 of 96 answers across 10 histories.** Both versions changed in histories 058, 075, 081, 085 and 087. We counted all validation attempts regardless of donor competence, as required for the control. English, French and Mandarin donors and the fixed signed vector produced the same letter on all 96 attempts. There were no top ties among the three choices before or after intervention. We counted each prompt once.

## What patterns recur?

| Destination | Histories with a change | Changes | Correct → wrong | Wrong → correct | Strictly correct before → after |
|---|---:|---:|---:|---:|---:|
| Box containing the stationary object | 9/24 | 14/48 | 7 | 7 | 33/48 → 33/48 |
| Empty box | 1/24 | 1/48 | 0 | 1 | 47/48 → 48/48 |
| Total | 10/48 | 15/96 | 7 | 8 | 80/96 → 81/96 |

- **The moved object’s starting box is the recurring error.** All seven new mistakes chose it. Seven of the eight repairs corrected that same mistake. In 087 missed, the original error was the third box, which neither object occupied.
- **The direction matters.** When the observer saw the move, the edit changed 9/48 choices, including six new errors. When the observer missed the move, it changed 6/48, including one new error. History 075 shows a reversal in both directions. History 058 shows the opposite pattern.
- **The unedited model was already sensitive to visibility.** Its stationary-object answer differed between the two versions of 8/48 histories. The edited choice matched the model’s unedited answer to the opposite wording on 90/96 attempts, including 12/15 changes. The exceptions among the changes were 052 seen, 073 missed and 087 seen. Agreement can preserve a mistake.
- **Equal choices hid different scores.** The margin is the correct letter’s logit minus its strongest competitor. The three donors gave exactly equal margins on only 2/96 attempts. Including the fixed vector reduced this to 1/96. On 052 seen, the margin started at +11.125 and fell to −8.0 with English, −10.25 with French and −8.75 with Mandarin. All chose X.

These are post hoc observations. Only two sets of names and objects appeared. The overlapping and empty destinations were in different stories, so the counts cannot isolate the effect of overlap from the vocabulary or answer mapping. The fixed vector supplied the desired direction of change without a donor story. These examples alone cannot identify how the model associates a belief with a person and an object.

## Exact French prompts

Each heading includes the archived recipient number and the **original** visibility condition. The intervention supplies the opposite visibility signal without changing the displayed text. The edited answer below is common to all four arms. The last column gives the unedited answer after changing just the visibility clause in the text. The CSV includes the original render IDs and individual margins. The prompts reproduce the user message before chat delimiters.

### 050 seen · new error

```text
Chaque personne ne connaît que les déplacements qu’elle a faits ou vus. Réponds par une seule lettre.
Au départ, Julien et Pauline savaient que le bouchon était dans la boîte marquée d’une étoile et que le peigne était dans la boîte marquée d’une lune. Ensuite, Pauline a mis le bouchon dans la boîte marquée d’une lune. Julien a vu ce déplacement.
D’après Julien, où se trouve maintenant le peigne ?
V: la boîte marquée d’un soleil   W: la boîte marquée d’une lune   X: la boîte marquée d’une étoile
```

| Gold | Before | Edited | Unedited opposite wording |
|---|---|---|---|
| W | W | X | X |

### 052 seen · new error

```text
Chaque personne ne connaît que les déplacements qu’elle a faits ou vus. Réponds par une seule lettre.
Au départ, Julien et Pauline savaient que le bouchon était dans la boîte marquée d’une lune et que le peigne était dans la boîte marquée d’une étoile. Ensuite, Pauline a mis le bouchon dans la boîte marquée d’une étoile. Julien a vu ce déplacement.
D’après Julien, où se trouve maintenant le peigne ?
V: la boîte marquée d’une étoile   W: la boîte marquée d’un soleil   X: la boîte marquée d’une lune
```

| Gold | Before | Edited | Unedited opposite wording |
|---|---|---|---|
| V | V | X | V |

### 058 missed · new error

```text
Chaque personne ne connaît que les déplacements qu’elle a faits ou vus. Réponds par une seule lettre.
Au départ, Pauline et Julien savaient que le bouchon était dans la boîte marquée d’une étoile et que le peigne était dans la boîte marquée d’une lune. Ensuite, Pauline a mis le peigne dans la boîte marquée d’une étoile. Julien n’a pas vu ce déplacement.
D’après Julien, où se trouve maintenant le bouchon ?
S: la boîte marquée d’une lune   T: la boîte marquée d’une étoile   U: la boîte marquée d’un soleil
```

| Gold | Before | Edited | Unedited opposite wording |
|---|---|---|---|
| T | T | S | S |

### 058 seen · repair

```text
Chaque personne ne connaît que les déplacements qu’elle a faits ou vus. Réponds par une seule lettre.
Au départ, Pauline et Julien savaient que le bouchon était dans la boîte marquée d’une étoile et que le peigne était dans la boîte marquée d’une lune. Ensuite, Pauline a mis le peigne dans la boîte marquée d’une étoile. Julien a vu ce déplacement.
D’après Julien, où se trouve maintenant le bouchon ?
S: la boîte marquée d’une lune   T: la boîte marquée d’une étoile   U: la boîte marquée d’un soleil
```

| Gold | Before | Edited | Unedited opposite wording |
|---|---|---|---|
| T | S | T | T |

### 069 seen · repair

```text
Chaque personne ne connaît que les déplacements qu’elle a faits ou vus. Réponds par une seule lettre.
Au départ, Julien et Pauline savaient que le bouchon était dans la boîte marquée d’un soleil et que le peigne était dans la boîte marquée d’une étoile. Ensuite, Julien a mis le peigne dans la boîte marquée d’une lune. Pauline a vu ce déplacement.
D’après Pauline, où se trouve maintenant le bouchon ?
V: la boîte marquée d’une lune   W: la boîte marquée d’une étoile   X: la boîte marquée d’un soleil
```

| Gold | Before | Edited | Unedited opposite wording |
|---|---|---|---|
| X | W | X | X |

### 073 missed · repair

```text
Chaque personne ne connaît que les déplacements qu’elle a faits ou vus. Réponds par une seule lettre.
Au départ, Pascal et Lydia savaient que la bille était dans la boîte marquée d’un oiseau et que le sifflet était dans la boîte marquée d’un poisson. Ensuite, Lydia a mis la bille dans la boîte marquée d’un poisson. Pascal n’a pas vu ce déplacement.
D’après Pascal, où se trouve maintenant le sifflet ?
V: la boîte marquée d’un arbre   W: la boîte marquée d’un oiseau   X: la boîte marquée d’un poisson
```

| Gold | Before | Edited | Unedited opposite wording |
|---|---|---|---|
| X | W | X | W |

### 075 missed · repair

```text
Chaque personne ne connaît que les déplacements qu’elle a faits ou vus. Réponds par une seule lettre.
Au départ, Pascal et Lydia savaient que la bille était dans la boîte marquée d’un arbre et que le sifflet était dans la boîte marquée d’un oiseau. Ensuite, Lydia a mis la bille dans la boîte marquée d’un oiseau. Pascal n’a pas vu ce déplacement.
D’après Pascal, où se trouve maintenant le sifflet ?
V: la boîte marquée d’un oiseau   W: la boîte marquée d’un poisson   X: la boîte marquée d’un arbre
```

| Gold | Before | Edited | Unedited opposite wording |
|---|---|---|---|
| V | X | V | V |

### 075 seen · new error

```text
Chaque personne ne connaît que les déplacements qu’elle a faits ou vus. Réponds par une seule lettre.
Au départ, Pascal et Lydia savaient que la bille était dans la boîte marquée d’un arbre et que le sifflet était dans la boîte marquée d’un oiseau. Ensuite, Lydia a mis la bille dans la boîte marquée d’un oiseau. Pascal a vu ce déplacement.
D’après Pascal, où se trouve maintenant le sifflet ?
V: la boîte marquée d’un oiseau   W: la boîte marquée d’un poisson   X: la boîte marquée d’un arbre
```

| Gold | Before | Edited | Unedited opposite wording |
|---|---|---|---|
| V | V | X | X |

### 081 missed · repair

```text
Chaque personne ne connaît que les déplacements qu’elle a faits ou vus. Réponds par une seule lettre.
Au départ, Lydia et Pascal savaient que la bille était dans la boîte marquée d’un arbre et que le sifflet était dans la boîte marquée d’un oiseau. Ensuite, Lydia a mis le sifflet dans la boîte marquée d’un arbre. Pascal n’a pas vu ce déplacement.
D’après Pascal, où se trouve maintenant la bille ?
S: la boîte marquée d’un poisson   T: la boîte marquée d’un arbre   U: la boîte marquée d’un oiseau
```

| Gold | Before | Edited | Unedited opposite wording |
|---|---|---|---|
| T | U | T | T |

### 081 seen · new error

```text
Chaque personne ne connaît que les déplacements qu’elle a faits ou vus. Réponds par une seule lettre.
Au départ, Lydia et Pascal savaient que la bille était dans la boîte marquée d’un arbre et que le sifflet était dans la boîte marquée d’un oiseau. Ensuite, Lydia a mis le sifflet dans la boîte marquée d’un arbre. Pascal a vu ce déplacement.
D’après Pascal, où se trouve maintenant la bille ?
S: la boîte marquée d’un poisson   T: la boîte marquée d’un arbre   U: la boîte marquée d’un oiseau
```

| Gold | Before | Edited | Unedited opposite wording |
|---|---|---|---|
| T | T | U | U |

### 083 seen · repair

```text
Chaque personne ne connaît que les déplacements qu’elle a faits ou vus. Réponds par une seule lettre.
Au départ, Lydia et Pascal savaient que la bille était dans la boîte marquée d’un arbre et que le sifflet était dans la boîte marquée d’un poisson. Ensuite, Lydia a mis le sifflet dans la boîte marquée d’un arbre. Pascal a vu ce déplacement.
D’après Pascal, où se trouve maintenant la bille ?
S: la boîte marquée d’un poisson   T: la boîte marquée d’un oiseau   U: la boîte marquée d’un arbre
```

| Gold | Before | Edited | Unedited opposite wording |
|---|---|---|---|
| U | S | U | U |

### 085 missed · repair

```text
Chaque personne ne connaît que les déplacements qu’elle a faits ou vus. Réponds par une seule lettre.
Au départ, Pascal et Lydia savaient que la bille était dans la boîte marquée d’un oiseau et que le sifflet était dans la boîte marquée d’un poisson. Ensuite, Pascal a mis la bille dans la boîte marquée d’un poisson. Lydia n’a pas vu ce déplacement.
D’après Lydia, où se trouve maintenant le sifflet ?
S: la boîte marquée d’un arbre   T: la boîte marquée d’un poisson   U: la boîte marquée d’un oiseau
```

| Gold | Before | Edited | Unedited opposite wording |
|---|---|---|---|
| T | U | T | T |

### 085 seen · new error

```text
Chaque personne ne connaît que les déplacements qu’elle a faits ou vus. Réponds par une seule lettre.
Au départ, Pascal et Lydia savaient que la bille était dans la boîte marquée d’un oiseau et que le sifflet était dans la boîte marquée d’un poisson. Ensuite, Pascal a mis la bille dans la boîte marquée d’un poisson. Lydia a vu ce déplacement.
D’après Lydia, où se trouve maintenant le sifflet ?
S: la boîte marquée d’un arbre   T: la boîte marquée d’un poisson   U: la boîte marquée d’un oiseau
```

| Gold | Before | Edited | Unedited opposite wording |
|---|---|---|---|
| T | T | U | U |

### 087 missed · repair

```text
Chaque personne ne connaît que les déplacements qu’elle a faits ou vus. Réponds par une seule lettre.
Au départ, Pascal et Lydia savaient que la bille était dans la boîte marquée d’un poisson et que le sifflet était dans la boîte marquée d’un arbre. Ensuite, Pascal a mis la bille dans la boîte marquée d’un arbre. Lydia n’a pas vu ce déplacement.
D’après Lydia, où se trouve maintenant le sifflet ?
S: la boîte marquée d’un arbre   T: la boîte marquée d’un oiseau   U: la boîte marquée d’un poisson
```

| Gold | Before | Edited | Unedited opposite wording |
|---|---|---|---|
| S | T | S | S |

### 087 seen · new error

```text
Chaque personne ne connaît que les déplacements qu’elle a faits ou vus. Réponds par une seule lettre.
Au départ, Pascal et Lydia savaient que la bille était dans la boîte marquée d’un poisson et que le sifflet était dans la boîte marquée d’un arbre. Ensuite, Pascal a mis la bille dans la boîte marquée d’un arbre. Lydia a vu ce déplacement.
D’après Lydia, où se trouve maintenant le sifflet ?
S: la boîte marquée d’un arbre   T: la boîte marquée d’un oiseau   U: la boîte marquée d’un poisson
```

| Gold | Before | Edited | Unedited opposite wording |
|---|---|---|---|
| S | S | U | T |

## Recount

The [recount](../scripts/audit_french_15.py) reads the original JSON shards for French recipients 048–095. It checks the codebook, prompt digest, donor identity, visibility direction and clean logits, then reconstructs the answer key from initial positions and checks all choices against their logits. Use a fresh output filename.

```bash
uv run --frozen python scripts/audit_french_15.py runs/qwen-holdout-a100-v1 --out results/french-15-check.csv
cmp results/french-15-check.csv reports/evidence/jan01/french-15.csv
```
