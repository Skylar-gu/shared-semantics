# Which checkpoints can test when cross-language exchange emerges?

30 December 2026 · Inventory of base models and training stages for the [proposal](../context/Language_Invariant_ToM_Proposal%20%281%29.pdf), page 2

**Apertus 8B 2509 offers the clearest accessible time axis.** Its training repository separates pretraining from context extension and labels pretraining branches by cumulative tokens. BLOOM 7B1 offers an independent multilingual endpoint for screening. The public BLOOM archive has duplicate weights under two step numbers and few usable intermediate safetensors. Neither model's availability establishes the competence needed to interpret exchange.

This inventory checks file metadata and tokenizer compatibility. It reports no model predictions. It uses public Hugging Face model records, reference lists, and the actual file entries at each selected revision. In particular, a repository-level safetensors summary can describe the default revision even on a tag with only a legacy weight file.

## One comparable pretraining series

[Swiss AI's Apertus 8B](https://huggingface.co/swiss-ai/Apertus-8B-2509) is a multilingual decoder trained from scratch. Its API reports `apertus`, Apache 2.0 and ungated access. The repository also publishes a [usage policy](https://huggingface.co/swiss-ai/Apertus-8B-2509/blob/3162c99675aa588097cecd4a24b9aa1f712af477/USAGE_POLICY.md). The [reference inventory](https://huggingface.co/api/models/swiss-ai/Apertus-8B-2509/refs) lists 44 token-labelled pretraining checkpoints, 27 separate long-context checkpoints and main. Main and the 15T pretraining endpoint have different configurations and weight hashes. The table gives a possible sampling grid within pretraining. All ten pinned revisions list four safetensors shards, the same tokenizer and configuration identifiers and distinct first-shard hashes.

| Cumulative tokens | Branch | Immutable revision |
|---:|---|---|
| 210B | step50000-tokens210B | [4d1413654b70c14a00c6c3179fc227b5d155ce9e](https://huggingface.co/swiss-ai/Apertus-8B-2509/tree/4d1413654b70c14a00c6c3179fc227b5d155ce9e) |
| 1.050T | step250000-tokens1050B | [1d56454399306e0b66c0fc160143f9ff053a22ad](https://huggingface.co/swiss-ai/Apertus-8B-2509/tree/1d56454399306e0b66c0fc160143f9ff053a22ad) |
| 2.100T | step500000-tokens2100B | [72ee5e3f7b4b387250925ef169a890176a5be642](https://huggingface.co/swiss-ai/Apertus-8B-2509/tree/72ee5e3f7b4b387250925ef169a890176a5be642) |
| 4.200T | step1000000-tokens4200B | [b93c948b773faee1b59ca0aeec7a61f6341d921e](https://huggingface.co/swiss-ai/Apertus-8B-2509/tree/b93c948b773faee1b59ca0aeec7a61f6341d921e) |
| 6.014T | step1432000-tokens6014B | [333b12b18238f2bae005234dd1dd160b1096c754](https://huggingface.co/swiss-ai/Apertus-8B-2509/tree/333b12b18238f2bae005234dd1dd160b1096c754) |
| 8.072T | step1800000-tokens8072B | [d5dcc6787dd3fb1f14d7a8015366fa6f8666e926](https://huggingface.co/swiss-ai/Apertus-8B-2509/tree/d5dcc6787dd3fb1f14d7a8015366fa6f8666e926) |
| 10.172T | step2050000-tokens10172B | [46dc315fec26d57cfb76fe14076dbfb99a111497](https://huggingface.co/swiss-ai/Apertus-8B-2509/tree/46dc315fec26d57cfb76fe14076dbfb99a111497) |
| 11.852T | step2250000-tokens11852B | [19e6dfe8660c0aa1a5494e93b1cab48ec6a07c1a](https://huggingface.co/swiss-ai/Apertus-8B-2509/tree/19e6dfe8660c0aa1a5494e93b1cab48ec6a07c1a) |
| 13.952T | step2500000-tokens13952B | [57c9d5a5314a5d8a32b64cc9deb84043784fd74e](https://huggingface.co/swiss-ai/Apertus-8B-2509/tree/57c9d5a5314a5d8a32b64cc9deb84043784fd74e) |
| 15T | step2627139-tokens15T | [96982d7c559fab9c2b19b6934ad28499c5c341e9](https://huggingface.co/swiss-ai/Apertus-8B-2509/tree/96982d7c559fab9c2b19b6934ad28499c5c341e9) |

The two endpoints can reveal large changes in behavior or readout. They cannot establish an emergence order. Token counts are branch labels. Changes in curriculum, language exposure or optimization may coincide with a change in performance.

## Independent multilingual base model

[BigScience BLOOM 7B1](https://huggingface.co/bigscience/bloom-7b1/tree/6232703e399354503377bf59dfbb8397fd569e4a) is ungated, model type `bloom`, including English, French and Chinese in its language metadata. The [training paper](https://arxiv.org/pdf/2211.05100#page=21) describes its 30 blocks, ALiBi positions, 2,048-token context and 512-sequence global batch. The [BigScience BLOOM RAIL 1.0 license](https://huggingface.co/bigscience/bloom-7b1/blob/6232703e399354503377bf59dfbb8397fd569e4a/LICENSE) has use restrictions. Keep that license with the model. The two final safetensors files contain FP16 weights and total 14,138,070,768 bytes. A BF16 evaluation would be a cast from storage precision.

I checked the [eight official tags](https://huggingface.co/api/models/bigscience/bloom-7b1-intermediate/refs) using each tag's file list with blob metadata. The links below point to the exact records. All eight list only `pytorch_model.bin` for weights, omit the tokenizer and carry a legacy `BloomModel` configuration. The final model has `BloomForCausalLM`. The table gives SHA-256 prefixes of the archived weight files. No such file was downloaded or deserialized.

| Global step | Tag commit | Weight digest prefix |
|---:|---|---|
| 1,000 | [542b7052](https://huggingface.co/api/models/bigscience/bloom-7b1-intermediate/revision/542b7052ae04a6b849369d713da80a64a75a28f1?blobs=true) | b05e483e |
| 10,000 | [c603cf5b](https://huggingface.co/api/models/bigscience/bloom-7b1-intermediate/revision/c603cf5b00cf4cb45b156e7dc6926b9f50140d4c?blobs=true) | 7974efc5 |
| 50,000 | [12852643](https://huggingface.co/api/models/bigscience/bloom-7b1-intermediate/revision/12852643c9820648576c458dc4fc2406b6004dfe?blobs=true) | c697e80f |
| 100,000 | [eaf3dc9f](https://huggingface.co/api/models/bigscience/bloom-7b1-intermediate/revision/eaf3dc9f9a41ccf196af83c8b39c59cd9da5b8ed?blobs=true) | 4afd7dab |
| 150,000 | [46e142e6](https://huggingface.co/api/models/bigscience/bloom-7b1-intermediate/revision/46e142e6c68b49483a57cb3ea5fd4eb48e034b6e?blobs=true) | 34f2a67a |
| 200,000 | [1f628f1e](https://huggingface.co/api/models/bigscience/bloom-7b1-intermediate/revision/1f628f1ebb12612035aeafd996b3717b2b489080?blobs=true) | 4afd7dab |
| 250,000 | [5c0ce8ba](https://huggingface.co/api/models/bigscience/bloom-7b1-intermediate/revision/5c0ce8ba77718395595bdd4614ca647b77057462?blobs=true) | e5178d7f |
| 300,000 | [49689c76](https://huggingface.co/api/models/bigscience/bloom-7b1-intermediate/revision/49689c7620e2588b33dc64e2e8f33346864cfbc1?blobs=true) | 09643e4a |

The 100k and 200k digests match in full, `4afd7dab6ddf67e13d0590ee7c473260deb0d154f1382237f87063a249b21952`. Do not count them as separate observations or guess which step they represent. The [intermediate main revision](https://huggingface.co/api/models/bigscience/bloom-7b1-intermediate/revision/d8c970686f7e8c45ef56437a6b842de68498fbc4?blobs=true) lists one safetensors file. Its accompanying legacy file matches the 250k digest. That association alone cannot verify the converted tensors’ provenance. The [intermediate model card](https://huggingface.co/bigscience/bloom-7b1-intermediate) even uses a different model ID in its example. Require unambiguous training steps and verified compatible safetensors before constructing a trajectory.

## Other candidates

| Candidate | Verified endpoint and access | Consequence for the design |
|---|---|---|
| EuroLLM 9B | [Original](https://huggingface.co/utter-project/EuroLLM-9B/tree/1abc0071caf6ec97e963109ccad5867b7891452a) and [2512](https://huggingface.co/utter-project/EuroLLM-9B-2512/tree/7a1b77ab2e6bd0c3f8b8fae1574317f25067601d) both report `llama`, Apache 2.0 and automatic access gates. Anonymous reference queries returned 401. | The [original card](https://huggingface.co/utter-project/EuroLLM-9B) reports multilingual training including EN/FR/ZH on 4T tokens. The two releases alone establish no time series. The public MCore archives below would need lineage and conversion checks. |
| Apertus 1.5 8B | [Base](https://huggingface.co/swiss-ai/Apertus-v1.5-8B-base/tree/1e28c426548b1853c11e9dbd386e27accbdad19f) reports `apertus1p5`, Apache 2.0 and automatic gating. Anonymous reference query returned 401. | The [family card](https://huggingface.co/swiss-ai/Apertus-v1.5-8B) identifies 4T additional multimodal tokens after Apertus 1.0 and intermediate branches. The [base endpoint](https://huggingface.co/swiss-ai/Apertus-v1.5-8B-base) includes context extension. Treat this as a separate phase in the same family. |
| OLMo 3 7B | [Main](https://huggingface.co/allenai/Olmo-3-1025-7B/tree/a81bae42db3975be1671e27b9c9a56da1a9f980f) and [stage1-step1413814](https://huggingface.co/allenai/Olmo-3-1025-7B/tree/373bad25002f1624757a73235c5ca844c6375c25) are public. Model type `olmo3`, Apache 2.0. | The [inventory](https://huggingface.co/api/models/allenai/Olmo-3-1025-7B/refs) has 1,421 stage-1 branches. The [card](https://huggingface.co/allenai/Olmo-3-1025-7B) labels the model English and distinguishes 5.93T initial tokens, 100B mid-training and 50B long-context tokens. Some mid-training experiments branch from 2T. An English-heavy control is defensible. French and Mandarin task competence remain unverified. |

EuroLLM's publicly listed [MCore phase 1](https://huggingface.co/utter-project/eurollm-9b-mcore-phase1/tree/4454c3b3125ac53c331200fe85761b8f69be4a28), [phase 2](https://huggingface.co/utter-project/eurollm-9b-mcore-phase2/tree/9a7d25eb193e47d61579a0b24fa5952912960397), [phase 3](https://huggingface.co/utter-project/eurollm-9b-mcore-phase3/tree/b72f5e7393b48f4ceb4847480e72cfaf2e76f7cb) and [long-context](https://huggingface.co/utter-project/eurollm-9b-mcore-phase3-long-context/tree/76060b72184fef4368cde6b5c3a0a05250f98014) repositories contain split tar archives of roughly 114–115 GB each. Their API records omit the model type and license. These artifacts are unsuitable for the current Transformers-only staging method. No gate was accepted and no archive was fetched.

## What would identify a developmental difference?

Hold the recipient and question fixed when comparing a French donor with the English rendering of the same donor event. Test both directions, a same-value exchange and the unaffected physical and other-agent questions. Keep worlds and wordings fixed across time. Refit each checkpoint's probes, intervention bases and any mapping on their respective disjoint fit subsets. Include a signed-mean control since the [map audit](map-audit.md) showed how easily an alignment can supply the visibility sign.

A convincing lag requires an **earlier competent checkpoint** at which a cross-language classifier generalizes and both monolingual exchanges work, while cross-language exchange falls meaningfully below its matched within-language control. It then requires a **later competent checkpoint** where that deficit closes with high specificity. Show uncertainty on the paired change in the gap across checkpoints. A wide interval crossing the noninferiority margin cannot establish an earlier deficit. If the earliest competent checkpoint already shows transfer, the onset could precede it. If competence never holds, the ordering is unidentified.

## Recheck the local snapshots

```bash
export PYTHONPATH=src
uv run --frozen python -m experiments.apertus stage
uv run --frozen python -m experiments.stage_bloom stage
uv run --frozen python -m experiments.stage_early stage
```

These CPU staging commands use dedicated temporary directories under `/dev/shm` and preserve 10 GiB of free space. On an existing staged copy, use `apertus validate`, `stage_bloom verify` and `stage_early verify` with the same module invocation. The early checkpoint check uses the final snapshot's manifest. No remote model code is required. The BLOOM tokenizer produced one token each for space-prefixed English red and white (5518, 23487), space-prefixed French rouge and blanche (50952, 86816), and Mandarin 红 and 白 (9291, 4162). The same one-token property held at every complete task prompt boundary for all three snapshots.

I verified all four 210B and all four 15T Apertus shards against the pinned SHA-256 values. The six other files, including tokenizer, configuration and index, had identical contents between these two releases. Both final BLOOM shards and its six supporting files passed their pinned digest checks. The three staged snapshots left 15.60 GB free in shared memory. The earlier [Apertus configuration warning](replication-readiness.md) also appears on the 210B checkpoint.

Running `experiments.proposal.prepare` on CPU produced 1,344 story records and 5,184 questions per snapshot. Both Apertus endpoints had identical tokenized input digests, including answer indices. The longest question was 165 tokens for Apertus and 125 for BLOOM. These are preparation counts. Each language and wording covers 96 changed observer pairs and 96 unchanged pairs for each of the mover and physical questions.

| Checkpoint | Story digest | Question digest |
|---|---|---|
| Apertus 210B and 15T | `8d3bc76f9a0ebec5964f04c895873794011ae12425bb2ce0c98d3177d72b1d5f` | `482bec308ba5324d0fc6d16e209e7ffe3ff4707aab4543272afb92f9030c4a30` |
| BLOOM 7B1 | `838b48af74e2ec32245478b62bd0df129e337a7016ef6a058be3b32ded26d917` | `8dc668307b617ec502af2e132649541d98a16abf78179f1a44514e02c52c19f2` |
