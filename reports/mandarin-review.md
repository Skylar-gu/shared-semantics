# Mandarin wording and token alignment audit

**The original wording reverses a prompt-length cue across templates.** In all 96 seed-30 Mandarin pilot observer pairs, seeing the move shortens the explicit prompt by one Qwen token. In all 96 paraphrased pairs, seeing the move lengthens it by one. The learned patch also starts on a different kind of linguistic material. These are measurable confounds when interpreting transfer. This audit used the local tokenizer and the simulator on CPU only. Independent review by fluent Mandarin readers remains pending.

## What the patch actually covers

The table shows token pieces after the observer name for the one-move user story inside the Qwen chat template. Square brackets mark the current four-position intervention, beginning at the last visibility subtoken. The punctuation token includes the newline before the question. Earlier events in a longer story need separate offset checks.

| Template | Seen | Unseen | Seen minus unseen length |
|---|---|---|---:|
| Explicit | [看到了 · 这次 · 移动 · 。\n] | 没有 · [看到 · 这次 · 移动 · 。\n] | −1 |
| Paraphrase | 目睹 · [了 · 这次 · 移动 · 。\n] | [错过了 · 这次 · 移动 · 。\n] | +1 |
| Proposed matched root | 看见 · [了 · 这次 · 移动 · 。\n] | 没 · [看见 · 这次 · 移动 · 。\n] | 0 |
| Proposed formal root | 目睹 · [了 · 这次 · 移动 · 。\n] | 没 · [目睹 · 这次 · 移动 · 。\n] | 0 |

In the explicit negative, the intervention leaves the overt negation token untouched. In the affirmative paraphrase it leaves the verb stem untouched and starts on an aspect marker. A contextualized vector can still encode earlier tokens. These observations identify a difference in the intervention addresses and do not determine what information was encoded. In particular, consider the [patch magnitude results](selectivity.md) before attributing a performance drop to semantics.

To reproduce the token check, run this from the repository root with a local copy of the pinned model.

```bash
PYTHONPATH=src HF_HUB_OFFLINE=1 uv run --frozen python - <<'PY'
from collections import Counter
from os import environ
from transformers import AutoTokenizer
from shared_computation.generate import worlds
from shared_computation.render import render, VISIBILITY
from shared_computation.score import encode

tok = AutoTokenizer.from_pretrained(
    environ.get("QWEN_PATH", "/root/models/Qwen2.5-14B-Instruct"), local_files_only=True
)
VISIBILITY.update(see={"zh": ("没看见", "看见了")}, witness={"zh": ("没目睹", "目睹了")})
for template in ("explicit", "paraphrase", "see", "witness"):
    rows = [render(w, "zh", template, "observer", v)
            for w in worlds(30) for v in (False, True)]
    encode(rows, tok, 512)
    print(template, Counter(b["tokens"] - a["tokens"]
                            for a, b in zip(rows[::2], rows[1::2])))
    for boundary in ("observer", "visibility"):
        def pieces(r):
            p = r["positions"]
            start = p[boundary] + int(boundary == "observer")
            return tuple(tok.decode([i]) for i in r["ids"][start:p["event_end"]+1])
        print(boundary, Counter(map(pieces, rows)))
PY
```

## Wording decisions

1. **Keep the belief question neutral.** The current 小林认为钥匙在哪个盒子里？ asks for the character's judgment. A minimal alternative is 小林觉得钥匙在哪个盒子里？. Both verbs were single tokens in the checked example. Avoid 以为 as an interchangeable wording. It can suggest an earlier, mistaken belief. 知道 presupposes knowledge, while 会去哪里找 asks for a prediction about behavior. [Brandt et al.](https://ira.lib.polyu.edu.hk/bitstream/10397/99997/1/Brandt_Makes_Complement_False.pdf) explicitly chose 觉得 for their Mandarin false-belief questions to avoid a lexical cue. This is a human experimental-design precedent. The [Ministry of Education entry for 認為](https://dict.revised.moe.edu.tw/dictView.jsp?ID=136182) and [entry for 以為](https://dict.revised.moe.edu.tw/dictView.jsp?ID=150872) also distinguish judgment from the latter's possible mistaken-assumption reading.
2. **Prefer same-root perception pairs.** 看到 and 看见 indicate successful perception. 看着 can describe watching without specifying what was seen. 没有看到 describes a missed past event. 不看 can instead suggest unwillingness or a general habit. Keep the affirmative completion marker and negative syntax natural. See [Wheatley, Unit 1](https://ocw.mit.edu/courses/res-21g-003-learning-chinese-a-foundation-course-in-mandarin-spring-2011/e997e90bb0ac79ea7d75c3d2f5fcf8b7_MITRES_21G_003S11_unit01.pdf). For a formal variant, [目睹](https://dict.revised.moe.edu.tw/dictView.jsp?ID=32985) specifically indicates direct visual experience, whereas [錯過](https://dict.revised.moe.edu.tw/dictView.jsp?ID=142384) can indicate missing an opportunity. The existing pair plausibly conveys the intended contrast in context but changes lexical roots, register, morphology and perceived opportunity.
3. **Make the event referent explicit in a separate condition.** 自己做过或亲眼看到的移动 is comprehensible, though 做过…移动 is awkward. [移動](https://dict.revised.moe.edu.tw/dictView.jsp?ID=150462) broadly covers changes in location or direction. A candidate for review is 每次有人挪动物品，只有动手的人和亲眼看见的人知道这件事。 For a specific event use 小芳把钥匙放进了红色盒子。小林看见了小芳移动钥匙的过程。 Replace 看见了 with 没看见 in its counterpart. Repeating actor and object gives an explicit referent. The prior [cue study](evidence/cue-summary.csv) already tested repeating only the object with a passive phrase, so label these distinct conditions. Do not mix a wording change with a change of temporal order.
4. **Separate access to the moved object from access to the box.** In the 48 two-event development histories, 21 first destinations coincide with the second object's starting box and 11 final destinations coincide. A reader might reasonably infer that seeing an object placed in a box reveals that box's other contents. That inference would violate the simulator's access rule. A separate condition can stipulate 盒子不透明。即使看到有人往盒子里放东西，也看不到盒子里原有的物品。两个人不会互相转告。 Include a matching rule about removals if the source is shared. Do not extend the existing hint about using the initial position after a missed move to repeated moves of the same object. The last observed position can then differ from the initial position.
5. **Keep question form distinct from answer presentation.** 是／否 works as a formal response scale. Mandarin speakers can also echo a predicate, as described in [Wheatley, Unit 3](https://ocw.mit.edu/courses/res-21g-003-learning-chinese-a-foundation-course-in-mandarin-spring-2011/7413ef603a88dea457928c1f6f8230bc_MITRES_21G_003S11_unit03.pdf). For the direct visibility query, cross 小林看到最后一次移动了吗？ and 小林有没有看到最后一次移动？ with the existing formal options and shorter 看到了／没看到／无法确定. Preserve letter mappings. This is a diagnostic of question and code use. It should not replace paired location accuracy.

## Controls before interpretation

- Test the matched-root pair with the original 认为 question first. Then change only the question verb. Preserve original rows, roles, codes, event order and both visibility directions. Record raw and both-correct scores. Analyze the change in visibility of the other event on matched histories. Keep both visibility variants and translations together during resampling.
- At a fixed decoder block, distinguish the original four-position patch, the three shared following tokens and a five-position full cue in equal-length conditions. Freeze sites and scale using fit data. Compare clean behavior, matched magnitudes, reverse shifts and random controls. The five-position intervention needs its own alignment and training. A four-position basis cannot be silently extended.
- [ToMBench](https://aclanthology.org/2024.acl-long.847.pdf) originated in Chinese, with English translations. Its false-belief component includes 100 samples and 600 questions in Table 1. Table 8 separates location and content cases and includes second-order questions. Report first-order belief, factual and second-order results separately where labels permit. A benchmark score is not a paired causal intervention. Keep released benchmark items out of fitting, following the [authors' guidance](https://github.com/zhchen18/ToMBench/blob/main/README.md).
- Ask two fluent readers familiar with simplified written Mandarin to independently reconstruct the starting positions, who moved each object, who saw each event, what else could have been seen and each person's final belief. Hide code keys and model predictions. Include shared and separate boxes, both event orders, both observer names and both polarity directions. Record disagreements by render ID, revise on development data and repeat review with new examples before using the wording for confirmatory claims. The cited dictionary uses traditional script. It does not settle regional preferences for the simplified drafts.
