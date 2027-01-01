# Audit brief: is the belief mechanism the same across languages?

31 December 2026. Requested by the project owner. Scope is every experiment finished by 01:49 UTC (9:49 AM China time). Runs still in progress are out of scope.

## The request, rewritten

> Act as an independent and sceptical auditor. You did not run these experiments. Decide how far they answer one question:
>
> **Are the mechanisms that produce theory-of-mind behaviour in language models the same across languages?**
>
> Take every claim the project makes and look for the easiest way it could be wrong. For each one, name the simplest rival explanation that fits the same numbers, then check whether a control already rules it out. Work from the code, saved predictions and evidence files. Treat the written reports as claims to test. Work down the five levels below, and say at which level each problem sits, because a problem at a low level undoes everything above it. Separate three kinds of finding: an error, a loophole (the result is right and the interpretation is not forced), and a gap (the question was never tested). Say what survives as clearly as what fails. For each serious loophole, give the cheapest test that would close it, and what each rival predicts for that test.

## Five levels

### Level 1. What the question assumes

| Word in the question | Assumption | How it could be wrong |
|---|---|---|
| Theory-of-mind behaviour | Right answers on these stories need a representation of another person's belief | A rule such as "if the sentence says saw, give the last box, otherwise the first" also scores perfectly with one move |
| Mechanism | There is one identifiable process that produces the answers | Many redundant routes, or a different route for each prompt |
| The same | Sameness has a clear test | Same answers, same direction, same location, same causal structure and same algorithm are five different claims |
| Across languages | The stories differ only in language | Translation quality, negation, word pieces, sentence length and training data also differ |

### Level 2. Rival hypotheses

- **H0, no belief mechanism.** The model uses a surface cue. Any sharing is sharing of the cue.
- **H1, shared.** One mechanism serves all languages.
- **H2, separate.** Each language has its own mechanism, with similar results.
- **H3, shared core.** Each language has its own way in and out, around one shared belief step.
- **H4, same algorithm, different code.** The steps match and the internal representations do not.

A result is evidence only to the extent that these predict different outcomes for it.

### Level 3. The chain of claims

Each link needs the ones before it.

1. Competence. The model does the task in each language, for the right reason.
2. Availability. The information can be read from its activity.
3. Use. The model relies on that information to answer.
4. Selectivity. Changing it changes only the intended person's belief about the intended object.
5. Composition. It combines correctly with other facts, such as where the object went.
6. Invariance. Links 1 to 5 hold in the same way across languages, and a signal from one works in another.
7. Generality. This holds for new wording, more languages, other models and through training.

### Level 4. How each link was measured

For each experiment: what was compared with what, which cases were counted and which dropped, what was chosen after seeing results, what the control rules out, and what a pass mark really guarantees.

### Level 5. The data and code underneath

Story generation and balance, shared names or boxes between donor and recipient, the token positions edited, how answers are scored, eligibility masks, tie handling, dependence between repeated cases, and whether the reported numbers follow from the saved files.

## Perspectives

| Field | Question it asks of this project |
|---|---|
| Causal inference | What intervention would tell H0 to H4 apart, and was it run? What is held fixed? |
| Mechanistic interpretability | Is the edit acting on the model's own mechanism, or pushing the output from outside? Is a direction the same thing as a mechanism? |
| Theory of mind | Do these stories need a belief to be represented? Which classic controls are missing? |
| Cognitive processing | Is belief updated while reading, or worked out when the question arrives? Is it memory, attention or inference that fails? |
| Linguistics and multilingual processing | Do the languages express seeing, missing and negation in comparable ways? Could English act as a pivot? |
| Learning and development | What would shared or separate mechanisms look like during training? |
| Measurement and statistics | How many independent observations are there? What was selected, and what survives correction? |

## Rules for auditors

- Read only. Do not edit, run or stop anything belonging to the project, and do not use the GPU.
- Never generate, open or score the `test` or `ood` splits.
- Cite a file and line, or a saved table, for every factual claim. Mark anything not checked as unverified.
- Say whether the project already admits each problem, and where.
