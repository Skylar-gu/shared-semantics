# What the experiments establish

1 January 2027 · [Reports by question](../reports/README.md) · [Decision log](experimental-decisions.md) · [December 30 snapshot](findings-2026-12-30.md)

**A model can use a shared cue about whether an observer saw a move. We have yet to show that a foreign story can reliably specify whose belief to change while preserving everyone else’s answers.** The most informative tests are those where a single yes/no cue would be insufficient.

## Read the denominators first

Alice and Bob know that a key starts in red. Bob moves it to blue. If Alice misses the move she should look in red. If she sees it she should look in blue. The answers about Bob and the physical location should stay blue.

- A **changed pair** is one history whose two visibility versions require different answers. The pair counts as correct only when both answers are right.
- An **edit** starts from one version and asks whether the new answer matches the other. Each pair allows two directions. A strict switch must beat every alternative. An eligible trial typically requires an initially correct recipient, and donor studies may also require correct donors.
- A **joint success** also leaves the designated control answers unchanged. A stable answer can be wrong. Some studies count all attempts, others only eligible ones. The reports specify which.

## Qwen and the meaning of the cue

On 56 changed pairs per language, a French donor gave the intended English result on 100/100 eligible attempts and kept all three controls stable on 95. A supplied-sign fixed shift reproduced all 112 directed choices. On the fresh pictured-box panel, **0/6 directions** cleared the complete transfer requirements. One successful donor comparison cannot establish the transfer of a person-specific belief. [Donor comparison](../reports/bridge.md) · [Fresh evaluation](../reports/audit-fixes.md)

An early [preference study](../reports/preference.md) compared a single pair of verbs. Across 32 other verbs the average affirmative-minus-negative shift aligned more strongly with seeing. Its cosine with the full seeing shift was 0.535 in English, 0.584 in French and 0.478 in Mandarin. Shared syntax and inflection remain possible explanations. [Matched random differences](../reports/negation.md)

Removing the part of the seeing edit aligned with the verb average left 14/162 switches toward “saw” and 156/168 toward “missed.” Of the 162 attempts toward “saw,” 147 retained the starting box and one chose the third. The destination gained ground on 119 of those 147 without winning. The exact removed part alone achieved 1/162 toward “saw,” compared with 146/162 for both parts combined. The effect of combining the two was also large for a random split. These are imposed changes to the edit vector. How the unedited model uses the cue is a separate [erasure question](../reports/qwen-ablation.md). [Exact decomposition](../reports/negation-margins.md)

## Why the control questions matter

The answer about an untouched object changed more often when both items ended up together. The same stories could fail on different examples after reordering the answer choices. In English, two displays each produced 20 changed stationary answers out of 192 attempts, yet only three starting and ending box transitions matched among the 36 affected in either display. [French cases](../reports/french-15.md) · [Order and translation](../reports/order-consistency.md)

A follow-up tested all six answer orders on 96 changed pairs per language. When order differed, French and Mandarin agreed on the exact stationary-box change in 3.2% of affected comparisons across languages, versus 6.7% within languages. Only this language pair had a clear additional drop after accounting for the three comparisons. [Six-order comparison](../reports/order-consistency.md#the-extra-cost-of-translation)

On 96 new Mandarin development pairs a fixed 1.421× multiplier improved local switches from 100/175 to 165/175. Of the latter, 158 kept the other three answers stable. Both halves passed the local screen. English and French still missed control requirements on the corresponding panel. This leaves bilingual qualification open. [Mandarin replication](../reports/recipient-binding.md)

## Apertus and two witnesses

The English two-box task scored 34, 66, 54, 96, 71 and 94 of 96 changed pairs at successive checkpoints. The first sampled pass at 11.852 trillion tokens did not persist at the next checkpoint. A block-15 classifier already recovered visibility for all 192 individual stories per language at the earliest checkpoint. The classifier could read a wording cue. [Training figures](../reports/development-plots.md)

Two different questions explain apparently conflicting results.

| Question | English result | What the experiment supplied |
|---|---|---|
| Can an edit change one selected witness and spare the other? | 435/685 eligible edits changed the intended answer and kept controls stable. | The experimenter picked the clause. Each witness had 384 changed pairs. [Selected clause](../reports/bridge.md#can-an-edit-leave-the-other-witness-alone) |
| Can the donor specify the assignment itself? | The clean model got 182/192 and 188/192 changed pairs right for the two witnesses. An independent donor switched both answers in 0/335 eligible attempts. | The model had to transfer the assignment with fixed clause order. [Independent donor](../reports/role-donor.md) |

## Prompts and language coverage

Qwen’s English two-move score rose from 21/85 to 63/85 with four examples, one pair below the 64-pair threshold. The handoff subset rose from 0/55 to 38/55. Question repetition gave no consistent improvement. The full Mandarin color check was added after discovering a tokenization issue. [Two moves](../reports/two-move-icl.md)

In the separate one-move prompt study, two examples with the seen story first gave 55/55 changed pairs in English, French and Mandarin, 25/55 in Kiswahili, 4/55 in Hausa and 1/55 in Yorùbá. Prompt sensitivity and pending fluent review limit language comparisons. [One move](../reports/monolingual-prompts.md) · [Translation audit](../reports/african-prompt-audit.md)

## Open questions

Which effects survive both a change of wording and a change of answer order? Can an independent donor identify the correct witness in a competent recipient? At which checkpoints do selective local and cross-language edits both qualify under the same test? These remain development questions. The locked and out-of-distribution panels remain sealed.
