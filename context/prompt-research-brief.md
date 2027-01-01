# Research brief for the prompt study

Which prompt changes help Qwen2.5-14B-Instruct distinguish what the observer believes from what is physically true across English, French, Mandarin, Kiswahili, Hausa and Yorùbá? Separate changes in answer ranking from changes in output format.

1. Review primary research on multilingual instructions, translation, false belief, answer constraints, example selection and ordering. Give contrary findings, exact design implications and limits on generalization.
2. Replicate the fixed English reminder against original wording on unseen one-move development stories. Keep the question, option codes, model, scoring and histories matched. Audit simulator labels and recount from logits.
3. Build a separate development panel for one-letter and one-word reminders and two same-language worked examples in both orders. Supply fluent reviewers with the actual materials. Use the same candidate menu across languages. Preserve all baselines.
4. Evaluate both answers in each changed pair jointly, missed and seen answers separately, unchanged physical controls and first-token behavior. Report paired uncertainty and every failed gate. Keep locked data sealed. Explain what would justify a new intervention run.
