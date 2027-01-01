# Independent audit of the earlier pilot

30 December 2026

The headline percentages are reproducible from the archived predictions. **The two-move denominator was 85.** Of 96 sampled histories, 11 returned the object to a location the observer would believe even without seeing the final move. The earlier analysis excluded those pairs. Both denominators matter.

| Both observer predictions correct | English | French | Mandarin |
|---|---:|---:|---:|
| One move, explicit visibility after move | 96/96 | 95/96 | 77/96 |
| Two moves, explicit, changed answers only | 21/85 | 48/85 | 24/85 |
| Two moves, explicit, all pairs | 29/96 | 56/96 | 33/96 |
| One move, room description before move | 1/96 | 12/96 | 10/96 |
| Two moves, room description, changed answers only | 2/85 | 0/85 | 1/85 |

One-move explicit observer accuracy was 192/192, 191/192 and 173/192. Physical accuracy was 190/192, 188/192 and 192/192 respectively. These meet the proposed point thresholds on this specific scoring rule. The scripts use one object, three of six box colours, no randomized answer codes, and one instruction per language. The new two-object coded task needs its own competence check.

When the earlier mover observed somebody else make the second move, the English model selected its own first destination in 55/55 cases. French selected it 31/55 times and got the other 24 right. Mandarin selected it 45/55 times and got the other 10 right. These counts apply to the explicit template. In the one-move room condition with the observer present, predictions matched the unseen gold answer 95/96, 81/96 and 76/96 times. That condition changes both the lexical cue and whether the visibility information comes before or after the move. Presence and watching also leave the object of attention less explicit. Cross cue and order independently before attributing the difference to a word.

## What was checked

Run the independent CPU tally from the repository root with access to the archived JSON files.

```bash
uv run python scripts/audit_prior.py /workspace/multilingual-develop-interp-results/2026-12-30_behaviour_pilot
```

Compare the hashes printed by the script with the audited inputs below.

| File | SHA-256 |
|---|---|
| pilot.json | `0acb07f1434c78a1ba33e02905231d83578cf965adea802eda3ab157d6b7f3ff` |
| pilot2.json | `a9bb43e4bf8b8e748184072b03e3cb17d1678343080063c96a022417ed17c788` |

The audit joins by move count, world index and final visibility. Both prior scripts use the same generator and seed 0. Only the second archive contains the event lists. A reverse lookup of the observer's last witnessed or self-produced event agreed with the recorded gold labels, and the saved predictions agreed with the correctness flags on all 8,064 rows. No prior Python script was executed. This checks internal consistency. The archives do not include raw logits or pinned weight revisions, so the exact predictions cannot be independently recovered from these files alone. Both scripts request BF16 inference from `/root/models/Qwen2.5-14B-Instruct`.

English and French explicit results come from the first archive. Mandarin explicit and all room results come from the second. The Mandarin explicit prompts match across the two runs, but the first run scored bare colour characters and the second scored colour plus 色. The local tokenizer assigns distinct token IDs to all six alternatives across those two formats. First-run Mandarin scored 76/96 and 25/85 respectively. English and French maximized over several first-token spellings. These constrained scores do not establish unrestricted word generation. A separate translation issue maps the fourth object to a watch in French and a book in English and Mandarin. Independent language review is pending.

## Checking the Qwen reference

[Prakash et al., ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0d1941f73833eb107939f62d323d6cc0-Abstract-Conference.html) study a different scenario with separate objects and an unknown answer. The reported numbers match full-rank accuracy in the [authors' Qwen results commit](https://github.com/Nix07/belief_tracking/commit/d14337bee15038b1dc1889c86671ae0017687356), checked at repository revision `0579347e3cf963d13d55edf041c7b595b0dcd88b`.

| Released condition | Decoder output layer and recorded accuracy |
|---|---|
| [Visibility source](https://github.com/Nix07/belief_tracking/blob/0579347e3cf963d13d55edf041c7b595b0dcd88b/results/causalToM_vis/Qwen2.5-14B-Instruct/visibility_lookback/source/20.json) | 20 → 0.9125 |
| [Answer pointer](https://github.com/Nix07/belief_tracking/tree/0579347e3cf963d13d55edf041c7b595b0dcd88b/results/causalToM_novis/Qwen2.5-14B-Instruct/answer_lookback/pointer) | 32 and 34 → 0.9875 |
| [Answer payload](https://github.com/Nix07/belief_tracking/tree/0579347e3cf963d13d55edf041c7b595b0dcd88b/results/causalToM_novis/Qwen2.5-14B-Instruct/answer_lookback/payload) | 44 → 0.975, 46 and 47 → 1.0 |

**The layer-20 token site is ambiguous.** The released [position table](https://github.com/Nix07/belief_tracking/blob/0579347e3cf963d13d55edf041c7b595b0dcd88b/scripts/patching_scripts/run_patching_exp_utils.py#L242-L249) defines the same visibility source key twice. Python keeps the second definition. After the [Qwen offset](https://github.com/Nix07/belief_tracking/blob/0579347e3cf963d13d55edf041c7b595b0dcd88b/scripts/patching_scripts/run_single_layer_patching_exps.py#L63-L66), that gives positions 182–193. A local Qwen tokenizer check on the [released templates](https://github.com/Nix07/belief_tracking/blob/0579347e3cf963d13d55edf041c7b595b0dcd88b/data/story_templates.json) with Dean, Beth, jar, cup, water and milk puts the question through the answer cue there. The overwritten range 175–181 covers the second visibility sentence. The JSON alone cannot resolve which code was run.

The [released filter](https://github.com/Nix07/belief_tracking/blob/0579347e3cf963d13d55edf041c7b595b0dcd88b/scripts/patching_scripts/run_patching_exp_utils.py#L353-L410) keeps pairs when both clean next-token answers are correct. The [single-layer driver](https://github.com/Nix07/belief_tracking/blob/0579347e3cf963d13d55edf041c7b595b0dcd88b/scripts/patching_scripts/run_single_layer_patching_exps.py) uses unrestricted argmax with stripped, lowercased text and defaults to FP32 for Qwen. No license file appeared in the inspected repository tree. The local reference driver uses independently written English stimuli and BF16. It tests both semantic sites at layer 20, a same-value donor sham and two later controls. Those controls use visibility examples and cannot reproduce the separate answer pointer and payload experiments. Treat the published numbers as orientation for this adaptation.
