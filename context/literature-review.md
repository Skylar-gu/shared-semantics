# What would count as shared computation?

Targeted review for the December pilot. The linked studies motivate different parts of the design. This is not a systematic novelty search.

## From behavior to a falsifiable intervention

[Chan et al., XToM](https://aclanthology.org/2026.acl-long.805/) report variation across five languages despite strong general language understanding. A score gap can arise at story comprehension, question resolution or answer production. Compare translations of one latent history, test physical facts and observer beliefs separately, and record probability outside the valid codes. A mixed-language question on a fixed story can help locate the difficulty. Independent bilingual review remains necessary.

[Bortoletto et al.](https://aclanthology.org/2025.findings-emnlp.1226/) find prompt-sensitive belief representations and show that activation edits can improve answers. That makes template variation a potential effect modifier. The earlier local pilot changed wording and clause order together. Cross both factors on the same worlds with an explicit object of perception, hold answer scoring constant and examine both visibility directions. A single move admits a shortcut where negation selects the starting box. Two events with opposite observation flags and the same final state distinguish this from selecting the queried agent’s last observation.

[Prakash et al.](https://belief.baulab.info/) propose indexed references and separate binding, visibility and answer lookbacks. This suggests comparing the event reference with a question-time pointer, including a coordinated edit when both must agree. Their model-specific results are calibration targets under their exact task. An event punctuation swap in our own prompts is a localization control. Strong effects at the output alone can reflect answer copying.

[Tang et al.](https://arxiv.org/abs/2605.30233) find parallel query-time aggregation on entity-state tasks and a removal shortcut that predicts behavioral failures. A comparable belief experiment should contrast pre-question and query-time decoding and patch earlier observations masked by later ones. Correct last-observed answers are compatible with incremental updates and with retrieval at query time. Distinguish those accounts by varying the query while holding the prefix and the intervention fixed.

## From a learned direction to a transport claim

[Geiger et al.](https://proceedings.mlr.press/v236/geiger24a.html) use gradient-based search for distributed alignments. Here we optimize only a low-rank basis on donor differences. [Makelov et al.](https://arxiv.org/abs/2311.17030) show how a subspace intervention can activate a dormant pathway. Require selective effects on new names, locations and codes, compare norm-matched random directions and test a prediction withheld from training. In particular a destination change should always affect the physical answer but affect the observer only when seen and still relevant. Evaluate the joint edit against the full vector of predicted answers. A successful answer flip alone leaves a steering explanation open.

[Körner et al.](https://arxiv.org/abs/2601.22851) trace multilingual lexical concept transfer during EuroLLM training using translation interventions. Use lexical transfer as a positive control for a harder question. Can a donor change which **recipient** event is retrieved while leaving recipient vocabulary intact? Compare a frozen native basis with a separate unsupervised coordinate map fit on aligned training stories. If mapping rescues transfer, the evidence supports a coordinate mismatch. If both fail, first check monolingual controls, span alignment and routing. A developmental comparison needs competent checkpoints at each stage and a separate model lineage for replication.

## Decision rule

Score both members of every observer pair and disclose the changed-answer denominator. Keep pilot and locked worlds separate. Only interpret transport after per-language competence and held-out selective within-language effects exceed prespecified gates. Evaluate uncertainty by resampling matched worlds together. The bounded claim concerns the tested operation, languages, checkpoints and templates.

## Mandarin and multilingual controls

[Brandt and colleagues, §3.2.3](https://ira.lib.polyu.edu.hk/bitstream/10397/99997/1/Brandt_Makes_Complement_False.pdf) chose 觉得 in a Mandarin false-belief task to avoid lexical bias. This motivates a matched question-verb comparison with 认为. A [study of 以为](https://yyyj.cbpt.cnki.net/portal/journal/portal/client/paper/1efd0549655e468f9e2ab1e95076628c) discusses pragmatic ambiguity, so substituting that verb could signal that a belief is mistaken. See the [Mandarin audit](../reports/mandarin-review.md) for perception verbs, answer forms and exact token boundaries. An experimental choice in research with children does not validate any model prompt.

[ToMBench](https://aclanthology.org/2024.acl-long.847/) originated in Chinese and includes a translated English version. The location stories test search predictions under asymmetric access. Answering both characters' questions in one story helps detect a strategy that always chooses the starting location. The synthetic assay instead holds the character fixed and toggles access. Neither task alone identifies the computations a model used.

[Belebele](https://aclanthology.org/2024.acl-long.44/) supplies parallel reading questions across 122 language variants, including written Simplified Chinese, Kiswahili, Hausa and Yorùbá. Its four-option format and general reading demands help contextualize very low synthetic scores. [IrokoBench](https://aclanthology.org/2025.naacl-long.139/) provides a further evaluation precedent for African languages using human translations. We used IrokoBench for design only. Digital resource level varies within and across communities and training exposure is unknown. The [screening design](../reports/african-language-design.md) lists language-specific review needs.
