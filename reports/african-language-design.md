# Screening Kiswahili, Hausa and Yorùbá

**Status** — Original machine-drafted prompts for exploratory behavioral screening. Independent speaker review is pending. No new donor pair, intervention site or locked evaluation is authorized by a high behavioral score alone.

## Why these three?

[Adelani et al., IrokoBench](https://aclanthology.org/2025.naacl-long.139/) cover these three languages in a human-translated African evaluation suite with inference, mathematical reasoning and multiple-choice knowledge tasks. [Bandarkar et al., Belebele](https://aclanthology.org/2024.acl-long.44/) provide parallel reading comprehension in 122 language variants, including `swh_Latn`, `hau_Latn` and `yor_Latn`. The latter offers a useful comparison when a model struggles to follow multiple-choice prompts. These papers informed language selection. The new stories were produced by the local simulator. Results on them should be reported separately from those benchmarks.

This initial selection varies negation, agreement and orthographic marking while keeping Latin script. It does not sample the continent representatively. The amount of training data available to this particular model in each variety is unknown. A score difference cannot measure the causal effect of resource level.

## What was held constant?

The screen uses all 96 seed-30 one-move pilot worlds, with the same two object banks, three box choices, initial knowledge, agent roles, mention orders and randomized codebooks as the earlier pilot. Names are localized. Every history appears with both visibility values and four questions. The questions ask for the observer's belief about the moved object, its real location, the mover's belief and the observer's belief about the stationary object. Each language supplies 768 prompts. Exactly 96 observer pairs per language change the gold answer. No pair is discarded. All other questions have invariant gold. There is only one template per language.

The original thresholds are at least 154/192 for each of observer and physical accuracy and 72/96 both-correct observer pairs. Report the other questions, failures by visibility state, probability outside the valid codes and performance by codebook. A standard Yorùbá alphabet lacks the letter C, which appears in the shared ABC answer set. A DEF comparison can flag a potential instruction issue. Codebook scores also depend on lexical and placement balance. A clean label intervention would rotate codes within each world.

| Language | Observation cue, seen / missed | Qwen chat tokens, min–max (mean) |
|---|---|---:|
| Kiswahili | aliona / hakuona | 206–218 (214.25) |
| Hausa | ya ga … / bai ga … ba, ta ga … / ba ta ga … ba | 215–230 (222.50) |
| Yorùbá | rí / kò rí | 305–322 (313.50) |

The local Qwen tokenizer checked all 2,304 chat prompts with each possible letter appended. Every continuation added a single distinct token without changing the prefix. All prompts fit the 512-token cap. The span for Hausa includes the phrase through final *ba*, because the negative marking is discontinuous. Semantic spans are for auditing these prompts and would need independent localization before patching.

## Linguistic checks and open questions

- **Kiswahili.** Consult [Swahili Academy on *kuona*](https://www.swahili.academy/word.php?code=kuona) and the [Swahili Learners’ Reference Grammar](https://www.maktaba.org/download/file/1236/Swahili_learners_reference_grammar_Katrina_daly_thompson_antonia_yetunde_f_larin_schleicher.pdf) on tense and agreement. The template uses the U-class locative for *ufunguo* and I-class agreement for *sarafu*, *pete* and *saa ya mkononi*. Ask whether *kitendo hicho* unambiguously picks out the transfer and whether *anafikiri* makes belief clear.
- **Hausa.** The [University of Wisconsin past-tense lesson](https://wisc.pb.unizin.org/lctlresources/chapter/past-tense-hausa/) illustrates the negative frame. [HausaDictionary](https://hausadictionary.com/makulli) lists both key and lock senses of *makulli*. Verify the intended key reading and whether *wannan canjin* unambiguously denotes the move. Check gender agreement in *ta/ya* and *tana/yana*, especially for *tsabar kuɗi*. The renderer preserves hooked consonants.
- **Yorùbá.** See the [University of Georgia grammar overview](https://africa.uga.edu/Yoruba/grammar.html) and [University of Texas Yorùbá Yé Mi, chapter 4](https://coerll.utexas.edu/yemi/pdfs/yy_ch4.pdf) for word order and color vocabulary. [Adelani et al. on domain and diacritics](https://aclanthology.org/2021.mtsummit-research.6/) motivate preserving tone and underdot distinctions. The renderer uses Unicode NFC. Check the singular coin reading of *owó ẹyọ*, the reference in *rí i tí wọ́n gbé e*, tone marks and the belief framing *rò pé*. Test alternative spellings only as separately logged conditions.

## Review protocol

For each language, have a fluent reviewer reconstruct agent, object, origin, destination, observed status and requested perspective before seeing the simulator key. Include both lexical banks, both movers and cases where two objects finish together or apart. Record alternate interpretations, the reviewer's language variety, any corrections and revised prompt checksums. Re-run every paired case under a revised template. Keep the original results.

Inspect representative prompts without answer labels from the repository root.

```bash
PYTHONPATH=src uv run --frozen python - <<'PY'
from shared_computation.african import panel
for row in panel(30):
    if int(row["world_id"].split("-")[-1]) in (0, 1, 6, 7):
        print(row["render_id"], row["text"], sep="\n")
PY
```
