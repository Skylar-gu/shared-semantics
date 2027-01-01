# Shared Semantics, Shared Computation?
## Research-first implementation specification · scalable GPU execution

**Date:** 30 December 2026  
**Audience:** coding agent implementing the research repository and running experiments.  
**Status:** research plan, not completed experiments.  
**Source of truth:** this specification operationalizes the accompanying research proposal (“Shared Semantics, Shared Computation.html”). If implementation choices conflict, preserve the causal question and document the deviation.

## 0. Mission and operating instructions

Determine whether a multilingual language model uses **functionally interchangeable representations of agent-conditioned information access** when computing beliefs across languages.

The central result is a selective, compositional test of **causal equivalence and its boundaries**, not a probing heatmap, a generic steering result, or a multilingual benchmark. The hypothesized variable is who observed which event. Do not assume a single visibility neuron, a persistent belief-state vector, or identical circuits across languages.

Build and execute in gated stages:

1. Deterministic simulator, data, model competence and probe baselines.
2. Within-language causal intervention discovery and validation.
3. Frozen cross-language transport tests, native and mapped.
4. Mechanistic explanation of failure or invariance, followed by independent model-family replication and a targeted external-validity test.
5. Developmental extension if a genuinely informative competent checkpoint trajectory exists.

Begin with a runnable minimal implementation, write tests, and run the pilot before launching expensive sweeps. GPU resources can be upgraded as needed; optimize for scientific validity, not remaining on a single L40S. Do not claim an experiment has been completed unless there are machine-readable results. If a gate fails, investigate and record the cause using fit/development data; do not tune on the locked test. Prefer a clean negative or a documented limitation over silently changing the hypothesis.

Do not finetune the LLM. No paid API or external inference service is necessary. Use local open-weight inference and train only probes, candidate low-rank intervention bases, and a small alignment map.

### Primary question

Can a change in an English representation of observation status be introduced into a Mandarin or French recipient story and cause the model to retrieve the **recipient's** correct counterfactual belief, while preserving its other answers?

### What would make this a compelling paper?

The strongest outcome is a mechanistic dissociation with explanatory power: models transfer lexical semantics readily, but transfer of bound variables and conditional belief computation either follows different rules or emerges at a different stage. Demonstrate this rather than presupposing it. A strong invariance finding is equally publishable if it survives compositional, cross-language and cross-model stress tests.

Distinguish three claims that are often conflated:

1. **Semantic alignment:** a decoder can read the same variable in both languages.
2. **Code compatibility:** the variable's representation can be transplanted without changing its coordinates (or after an independently fitted change of basis).
3. **Algorithmic equivalence:** selective interventions on a *family of abstract variables* obey the same causal model in both languages, including interactions, composition and held-out histories. Native transfer is not necessary for this claim; a single successful patch is not sufficient.

The decisive tests should compare alternative causal models, not just demonstrate successful steering. Use a visibility-gated last-observed-event abstraction, a recency-only abstraction, and a language-specific variant of the tested lookup/routing operation. Treat cumulative state updates vs query-time reconstruction as a separate implementation question; the same input/output causal abstraction can be realized by either. Do not conclude algorithms are identical solely from shared geometry or native transport. Do not infer distinct algorithms solely from failed native or mapped patching.

Prioritize an empirical result that could falsify each alternative:

| Outcome | Warranted interpretation |
|---|---|
| High probe transfer, low direct causal transfer, rescue by independent coordinate map | Semantic alignment does not ensure native causal compatibility; coordinate mismatch explains at least some loss |
| Both native and mapped transfer fail, yet each language independently fits the same abstraction | Equivalent high-level operations may coexist with incompatible low-level codes or insufficient alignment; diagnose routing/site mismatch |
| Independently validated abstractions predict different intervention response patterns across languages | Evidence for a conditional computation difference, subject to competing explanations and held-out falsification |
| Selective joint interventions generalize across languages, novel roles and events, with small transfer gap | Evidence for a shared tested operation over the specified domain |
| A diagnosed mechanism predicts new behavioral failures and selective repair | Strong explanatory result; report both successful repairs and regressions |

The central contribution should be stated with the same precision as the evidence, and with an explicit failure boundary. Avoid claims of universal language-independent mentalizing or cultural invariance. Do not make a model-family or language claim from one checkpoint or two language pairs.

Paper figure plan:
1. Same latent event history, independent surface renderings, causal oracle and intervention signature.
2. Behavioral competence and matched semantic/relational probe transfer (establish the dissociation baseline).
3. Native vs mapped causal transport matrices, within-language ceiling, sham, specificity and CIs.
4. Compositional intervention signature and competing algorithm predictions on held-out histories.
5. Mechanistic explanation, predicted failure and selective repair, or rigorous invariance boundary.
6. Replication across independently pretrained model families; developmental trajectory only if interpretable.

### Scientific anchors

- Prakash et al., *Language Models Use Lookbacks to Track Beliefs*, ICLR 2026: [final paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0d1941f73833eb107939f62d323d6cc0-Abstract-Conference.html), [project/data/code](https://belief.baulab.info/). Reproduce a narrow binding/visibility result first. Inspect the released model-specific scripts and exact templates; do not transplant Llama layer numbers into Qwen.
- Geiger et al., *Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations*, CLeaR 2024: [DAS](https://proceedings.mlr.press/v236/geiger24a.html).
- Körner et al., *When Meanings Meet*, EACL 2026: [cross-language lexical intervention precedent](https://arxiv.org/abs/2601.22851).
- Tang et al., *Do Language Models Track Entities Across State Changes?*, ICML 2026: [query-time reconstruction precedent](https://arxiv.org/abs/2605.30233).
- Chan et al., *XToM*, ACL 2026: [behavioral multilingual comparison](https://aclanthology.org/2026.acl-long.805/).
- Bortoletto et al., *Brittle Minds, Fixable Activations*, Findings of EMNLP 2025: [belief probing and steering precedent](https://aclanthology.org/2025.findings-emnlp.1226/).

The combination is the research gap under investigation, not a proven exhaustive novelty claim.

## 1. Hardware and execution constraints

### Starting machine and scaling policy

Start on the NVIDIA L40S, 48 GB VRAM ([official specification](https://www.nvidia.com/en-us/data-center/l40s/)). **It is a pilot machine, not a research constraint.** The user can obtain better GPUs at any time. Design every expensive stage to run on a configurable single- or multi-GPU backend. Discover scheduler, available disk, host RAM, CUDA driver, GPU count and memory before launching jobs. Support ordinary shell and optional scheduler wrappers. Do not assume a specific scheduler or interconnect.

Escalate hardware when profiled memory, throughput, model choice, or experiment coverage calls for it rather than degrading a scientifically valuable condition. Use larger-memory accelerator(s) for full-precision large-model inference, intervention optimization, and model-family replication; for a 70B BF16 model the bare weights alone are ~140 GB decimal before activations and allocator overhead, so size the device topology accordingly. Do not require exact numerical parity across sharding backends; establish behavioral/no-op intervention parity with tolerances. Parallelize independent language directions, seeds, model families and locked evaluation shards without duplicating data or overwriting results. Keep GPU cost and run time logged, but don't truncate the confirmatory study to fit one 48 GB device.

Model strategy:
- First reproduce the assay on Qwen2.5-14B-Instruct, or a capable smaller model for debugging.
- Main study: at least two independently pretrained, multilingual-capable model families with sufficient task competence. Prefer distinct training lineages and tokenizer families (e.g. Qwen plus an independently pretrained multilingual model), and pre-register the selection rationale and model revisions. A second size from the same family helps scaling analysis but is not independent family replication.
- Where scientifically useful, include a stronger larger checkpoint to separate representational incompatibility from ordinary task difficulty. A size series within one family can help establish that interpretation.
- Verify actual model-specific capabilities, license/access and intervention site validity. Do not pick only the best results after inspecting locked tests.

| Component | Default |
|---|---|
| Primary model | `Qwen/Qwen2.5-14B-Instruct`, pinned HF revision |
| Development fallback | `Qwen/Qwen2.5-7B-Instruct`, pinned revision; require competence gate |
| Dtype | BF16 model inference; FP32 intervention basis and optimizer |
| Framework | PyTorch + Hugging Face Transformers; fast tokenizer; scikit-learn for linear probes |
| Context | Start at 512 tokens max; increase to 768/1024 only when justified and profiled |
| Inference | Start batch 2–4, scale after profiling |
| Intervention search | Microbatch 1; accumulate gradients (e.g. 8–16 examples) |
| Attention | SDPA where compatible; eager only for targeted attention/circuit instrumentation |
| Seeds | Fixed fit/build seed; three search seeds for final selected subspaces |

Qwen2.5-14B-Instruct has about 14.7B parameters ([model card](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct)); BF16 parameters alone require approximately 29.4 GB decimal (27.4 GiB). This is **not** the total GPU footprint. Backpropagation through the frozen suffix for DAS retains activations; memory must be benchmarked at early, middle and late sites.

### Required memory strategy

- Set model to eval mode; set every model parameter `requires_grad_(False)`.
- Use `torch.no_grad()` for ordinary inference and donor caching. Do not wrap the gradient-bearing patched forward in inference mode or no-grad. Donor tensors used in backward must be ordinary detached tensors, not inference-mode tensors.
- Avoid returning hidden states for all layers during normal scoring. Register scoped hooks on selected layers/tokens. Remove hooks even on exceptions.
- Cache only necessary semantic-span vectors, selected layers, and final-token vectors. Stream shards to disk in BF16; do not hold the corpus on GPU. Convert to FP32 for probe fitting and basis optimization.
- Set `use_cache=False` for intervention/search; score answer tokens at the appropriate prompt-end position. Avoid allocating full sequence × vocabulary logits where the installed model API allows final-position-only logits; verify exact parity against ordinary forward.
- Use low-rank bases (start ranks 1, 4, 8; include 16 only if needed). Use low-rank bases rather than unnecessarily optimizing a full hidden-size-square rotation matrix. The low-rank constraint is also a meaningful selectivity guard; compare a small prespecified rank series.
- At batch 1, profile an actual gradient-bearing intervention at early/mid/late layers before committing to 14B. Save peak allocated AND reserved memory, tokens/s, forward/backward time.
- If OOM: reduce padding/context and microbatch; use only needed outputs, then validated suffix activation checkpointing if compatible with patch hooks. If 14B still cannot fit a required search, first upgrade to a larger-memory GPU or validated sharded backend if feasible. Use 7B for debugging or as a separately justified competent model, not as a replacement chosen solely for memory. Do not silently switch to quantization or mixed models. A quantized run is a separately labeled condition, not a direct replacement for BF16. Avoid CPU offload unless measured necessary.
- On the starting single GPU, keep one active GPU job and one loaded model at once. On upgraded resources, shard or parallelize deliberately; bound GPU memory/host RAM and leave headroom for longer examples.

### Storage and environment

Use a persistent model/cache volume and keep the repo/data/results in a persistent directory. An 80–90 GB volume can be workable for a single 14B checkpoint plus restrained caches; inspect free space first. Upgrade persistent storage before larger checkpoints, multiple model families, or substantial checkpoint-series caches. Avoid redundant downloads, use pinned revisions, and prune disposable caches only after verifying the outputs needed to reproduce the result. Set `HF_HOME`, `HF_HUB_CACHE`, `TORCH_HOME` and experiment output paths explicitly. Keep model weights out of git. Log per-shard estimated and actual size before bulk caching; estimate cache bytes as examples × sites × hidden dimension × bytes per element. Abort caching if less than 10 GB disk headroom remains. Save final metrics, configs and learned bases separately from disposable activation caches.

At bootstrap record `nvidia-smi`, GPU name/free VRAM, driver, CUDA/PyTorch versions, host memory, disk free space, git SHA, model/tokenizer commit, exact dependencies, attention backend and dtype. Pin working versions after smoke test. Do not request secrets unless a gated asset actually requires them.

## 2. Repository contract

Create one reproducible Python project.

```text
shared-computation/
  README.md
  pyproject.toml
  configs/
    pilot.yaml
    main.yaml
  src/shared_computation/
    world.py            # event simulator and causal oracle
    generate.py         # counterbalanced worlds and intervention pairs
    render.py           # EN/FR/ZH templates with semantic span metadata
    score.py            # constrained language-model scoring
    model.py            # load/freeze model and hook management
    cache.py            # versioned sparse activation shards
    probes.py           # linear probe training, evaluation and controls
    patch.py            # projection, contrast and matched-reference patches
    das.py              # low-rank gradient-based alignment search
    mapping.py          # independent orthogonal cross-language mapping
    evaluate.py         # IIA, specificity, pairing, uncertainty
    diagnose.py         # stage-specific intervention and repair tests
    cli.py
  scripts/
    bootstrap.sh
    run_pilot.sh
    run_phase1.sh
    run_phase2.sh
    run_phase3.sh
  tests/
  data/                 # generated JSONL/Parquet and split manifests
  runs/                 # config, manifests, metrics, logs, checkpoints
  reports/              # pilot and final Markdown/plots
```

Commands below define the expected CLI interface; adapt implementation as needed but keep it documented and executable:

```bash
python -m shared_computation.cli preflight --config configs/pilot.yaml
python -m shared_computation.cli generate --config configs/pilot.yaml
python -m shared_computation.cli validate-data --config configs/pilot.yaml
python -m shared_computation.cli benchmark --config configs/pilot.yaml
python -m shared_computation.cli behavior --config configs/pilot.yaml
python -m shared_computation.cli reproduce-causaltom --config configs/pilot.yaml
python -m shared_computation.cli probes --config configs/pilot.yaml
python -m shared_computation.cli localize --config configs/pilot.yaml
python -m shared_computation.cli fit-das --config configs/pilot.yaml
python -m shared_computation.cli transport --config configs/main.yaml
python -m shared_computation.cli diagnose --config configs/main.yaml
python -m shared_computation.cli report --config configs/main.yaml
pytest -q
```

Every GPU command supports `--resume`, `--seed`, and explicit run output directory. Write results in atomic shards and track completed example IDs so preemption cannot cause double counting. Keep run configuration immutable once a run begins. Save selected layer, token/span, rank, map, seed and model revision with every learned alignment. Prefer pip-installable project + shell scripts over notebooks-only experiments.

## 3. Data and causal simulator

### 3.1 Ground truth

Generate worlds, not translations of independently generated worlds. There are two named agents, two objects, three possible locations, one to four state-changing moves, and explicit per-event observation. Every initial location is known by both agents. A mover observes their own action. A nonmover's visibility is independently specified. Avoid ambiguous simultaneous events, inference about intention, uncertain observation, and cultural judgment.

State:
- `W[t, object]`: actual location after event t.
- `B[t, agent, object]`: last location actually observed (or produced) by that agent at or before t.
- `V[t, agent]`: whether that agent observed move t.

For each move of object o to d, set `W[o] = d`. For each observing agent a, set `B[a,o] = d`; otherwise leave it unchanged. Other objects and beliefs stay unchanged. Generate queries for physical state, each agent's belief, event visibility, mover/object identification and relevant query role. Include a query for last observed event index as a diagnostic (not a new main task).

The simulator must compute the answer after a high-level intervention by modifying the specified event attribute and replaying the rest of the history. Do not merely flip an answer label.

Example:

```text
t0: key in blue box, both agents know.
t1: Bob moves key to red box; Alice does not observe.
Physical key = red. Alice's belief = blue. Bob's belief = red.
do(V[t1,Alice]=true) -> physical red, Alice red, Bob red.
do(destination[t1]=green) -> physical green, Alice blue, Bob green.
do(visibility=true, destination=green) -> physical green, Alice green, Bob green.
```

The destination × visibility interaction is central: destination changes affect belief **conditionally** on observation. For multi-event worlds, replay later relevant observations and preserve cases whose later events mask an earlier intervention as specificity/negative controls.

### 3.2 Serialization

Store latent worlds separately from renderings. Each record includes:
- `world_id`, seed, sorted agent/object/location identifiers, initial locations, ordered event list, all states after each event.
- `render_id`, world ID, language, template family, exact text, structured semantic span offsets (role + event index), query type/agent/object, choice order, answer-code mapping, correct code and prompt checksum.
- `pair_id`, recipient world, donor base/counterfactual world, target variable/role/event index, intervention from/to value, clean answer, simulator-patched answer, changed-answer flag, unaffected query IDs, source/target language and difficulty stratum.

Implement stable IDs independent of language. Use normalized role IDs (agent 0/1, mover vs observer, object indices), not literal names, to match donors with recipients.

### 3.3 Renderers

English, French, Mandarin (simplified Chinese) as the initial panel. Start with simple grammatical templates authored for equivalent meaning, not one-to-one token translations. For the confirmatory study add at least one typologically or resource-distinct language with model-specific competence and independent bilingual verification, if identifiable. Predefine the selection/screening policy and report screened failures rather than selecting only successful languages. More languages alone are not novelty; choose contrasts that can test the distinction between lexical access, tokenization, relational binding and retrieval. Do not infer a causal effect of language-resource level from observational comparisons. Preserve chronology and explicit visibility. Use independent translation review before interpreting language effects: generate a small review sheet of adversarial examples and their semantic IDs; Skylar can verify Mandarin/English/French or a fluent reviewer can check each language. Automated rendering checks are necessary but not proof of translation quality.

Minimum variation:
- Multiple lexical templates and paraphrases per language.
- Counterbalanced agent mention order, names, objects and box/location names.
- Negation and observing/non-observing balanced; avoid templates where token position perfectly predicts visibility or correct answer.
- Same event history with context language and query language varied independently.
- Optional event-boundary language switch, only after clean monolingual render competence.
- For reversed *mention order* use explicit temporal language so physical chronology is unchanged.
- Two opposite visibility states across distinct events; same final physical state/different belief and vice versa.
- Held-out combinations (new agent/object names and multi-move compositions), not only held-out random seeds.

Record semantic spans as character offsets at rendering time, convert using tokenizer offset mapping where supported, verify against token IDs. Candidate extraction strategies: last subtoken, mean pooling for multi-token spans, and a fixed anchor. Keep positioned single-token patches separate from pooled-probe features; define multi-token patching explicitly. Record chat-template offsets and attention masks. Never align tokens solely by absolute position.

### 3.4 Answers and leakage prevention

Score model probability over three one-token answer codes, randomized in association with locations for every example. Validate the codes **in the actual tokenized prompt/completion context**. Use disjoint donor and recipient code sets in primary swap examples and disjoint lexical payloads (new people, objects, location words); rotate assignment so neither code set nor name predicts outcome. Verify answer codes are genuinely single tokens at continuation boundary and record their IDs. Use direct location-word scoring or a localized label format as a separately labeled robustness control if code following is poor.

Use forced-choice accuracy and log probability/logit margins, not free-form chain-of-thought as the main metric. Record raw probability over valid codes and probability mass outside them so constrained accuracy cannot hide failed instruction following.

### 3.5 Splits and example counts

Split by latent world, before rendering or creating donor pairs. All translations, queries, paraphrases and counterfactual variants of a world stay in that split. For every learnable stage, both donor and recipient belong to the same permitted split; no test world may enter training or map estimation.

- Pilot: 96 latent worlds; separate from main locked evaluation if used for design.
- Main: 1,000 fit worlds, 200 development worlds, 500 locked test worlds, 300 OOD worlds. Use fewer initially for feasibility; commit any revised counts before accessing locked test outputs.
- Begin with single final relevant move, then two to four moves and distractors. OOD splits hold out names, templates and selected action compositions.

Generate a fixed split manifest and checksum. Guard all fit commands from reading locked test IDs. Balance interventions by direction/value, query type, difficulty, positions and language.

## 4. Phase 1: competence and shared semantic variables

### 4.1 Behavioral gate

Run each world in EN/FR/ZH, score fact extraction, visibility, physical state, belief state, query role and counterfactual-pair consistency (both original and changed answers correct). Separate natural behavioral errors from instruction/code errors. Start with simple worlds, then increase complexity.

**Proposed gate:** >=80% clean belief and physical accuracy and >=75% correct counterfactual-pair consistency in each selected language for the simple task. Inspect per-variable accuracy as well. If failure: investigate rendered meaning, label-code format, model competence and difficulty on development data. Simplify or select a competent alternative, rather than interpret failed causal transport.

### 4.2 Probe experiments

For each candidate semantic span and layer train regularized logistic/linear probes on fit activations from one language; test within-language, same-language paraphrase transfer and cross-language transfer. Use identical labels, balanced classes and fixed preprocessing fitted only on training data. Run separate probes for:
- primitive observation / negation (whether a relevant event was observed);
- event identity, observer/observed identity and object;
- agent-conditioned event visibility: `V(t,a)`;
- physical location and belief for a specified agent/object;
- query role (which entity the question refers to), and last relevant event.

For a jointly bound variable, use contrastive examples with opposite visibility across agents/events while preserving marginal visibility counts. Test the role-conditioned label, not simply whether the prompt contains the word “not”. Use balanced source/target conditions and held-out names/event combinations.

At unqueried story boundaries compare decoding with the final query token. A strong final-query probe and weak pre-query probe is consistent with on-demand reconstruction, not proof that no distributed pre-query representation exists.

Initially scan 8–12 evenly spaced layer indices based on actual model config, selected semantic spans only; refine near best development layers. Use baseline frequency/recency, bag-of-words, token length/position, shuffled labels, random projection, and within-language paraphrase ceiling. Report balanced accuracy and paired prediction consistency. Geometric similarity is secondary.

### 4.3 Establish alternative computations, not just correlations

Probe role-conditioned visibility at matched event boundaries *before* the query and at query-time. Cross context-render language × query language × answer code format. Match semantics and approximate length/position; include same-language paraphrase controls. Measure evidence for pre-query state accessibility, query-specific retrieval and recency behavior with multiple independently constructed stories. These analyses generate explicit predictions for Phases 2–4, not proof of a particular algorithm.

**Deliverables:** `behavior.csv`, per-language confusion/error tables, `probe_metrics.parquet` and layer×site heatmaps. Do not claim causal role from probes.

## 5. Phase 2: identify and test causal subspaces

### 5.1 Counterfactual intervention design

Each donor contains a pair of stories differing in exactly the high-level intervention variable. Recipient is a different world with different lexical identities and answer mapping, matching the *abstract role* and initial value. Example:
- Donor base (English): Mary did not see a coin move from drawer to bag.
- Donor counterfactual: Mary sees the otherwise identical move.
- Recipient (Mandarin): Alice did not see a key move from blue to red.
- Intervention: change recipient Alice's visibility only.
- Expected new answer: **recipient red**, never donor bag. Physical state and Bob's belief are unchanged.

Visibility is the primary variable; destination and agent/event identity are indispensable complementary causal tests, not optional decorations. Implement a factorial intervention set: no change, visibility-only, destination-only, and visibility+destination from matched independent donor contrasts. For each, compute the expected target belief, physical state, other-agent belief and unrelated object query. Test both visibility directions and interventions at multiple event indices; include cases where later observation masks the effect of an earlier edit. Evaluate separate and joint interventions on the same recipients, including unseen combinations. Reserve the joint/compositional tests as genuinely held out where possible: train bases on individual-variable interventions and test the simulator-predicted joint intervention without further fitting. Use compatible reference/address edits where the abstraction requires them. The visibility-gated model predicts selective changes; a copy/recency shortcut will fail distinctive cases. Query the patched story with target belief, physical fact and unrelated-agent/other-object queries. Wherever possible, intervene on pre-question activations and use the same conceptual intervention for all queries (no fitting to individual answer outputs).

### 5.2 Localize before optimization

Reproduce a small number of released CausalToM reference/visibility interventions on the selected model. If model-specific available implementations differ, document adaptation and baseline results. Use that result to seed candidate sites. First perform same-language full-residual interventions (as localization controls only) on matched counterfactuals across a coarse grid: observation sentence, agent/object/state spans, early query spans, final prompt token. Use same-language positive controls and hold out unrelated queries. Full-residual results are not sufficient for the multilingual main claim.

For Prakash-style references, co-patch hypothesized address and pointer when they need to be consistent. A failed single-site intervention could reflect changing one half of a lookup key; test single-site and paired-site conditions. Keep query-time final-token-only intervention as a leakage diagnostic and secondary comparison, not primary evidence for relational computation.

### 5.3 Implement low-rank DAS

Let recipient activation h_r in R^d, donor activation h_s, and U in R^(d×k) with orthonormal columns. Projection swap:

```text
P = U U^T
h'_r = h_r + U [U^T (h_s - h_r)]
```

The selected coordinates are replaced; the orthogonal component is preserved. Implement without materializing P. For the main contrast-based patch described in the proposal:

```text
delta_s = h_s,cf - h_s,base
h'_r = h_r + alpha * U [U^T delta_s]
```

Fit the primary contrast intervention on English fit pairs; compare absolute projection replacement on development as sensitivity analysis. Difference vectors reduce, but don't guarantee removal of, lexical/payload differences. Match recipient and donor base variable values. Fix alpha on development only (primary default 1; predefined sensitivity sweep e.g. 0.5, 1, 2). Report effect magnitude.

Use a trainable FP32 matrix A in R^(d×k), parameterized with differentiable reduced QR or another verified Stiefel parameterization, U = orth(A), initialized randomly. Use a fixed rank for each fit. Compute the patch in FP32 then cast back to activation dtype. For multi-site patching train or define a separate basis per prespecified site; explicitly record any joint fit.

Pseudo-code (column-vector math, actual tensor batches use row convention):

```python
# model weights frozen; cached detached donor contrast
U = torch.linalg.qr(A.float(), mode="reduced").Q
def patch_hook(h_rec, delta_src):
    delta = delta_src.float()
    shift = (delta @ U) @ U.T
    return (h_rec.float() + alpha * shift).to(h_rec.dtype)

# install temporary hook at the exact selected layer/token coordinates
# replace a cloned activation slice, never modify cached tensors in place
logits = model_forward_with_patch(recipient, patch_hook)
loss = cross_entropy(select_answer_position_logits(logits), oracle_cf_token_id)
loss.backward()                # gradient must reach A through frozen model
optimizer.step()               # A only; no LLM weights
```

Optimize across many fit examples using their simulator-computed counterfactual answer. Start AdamW lr 1e-3, no weight decay, gradient accumulation 8, max 200–500 optimizer steps for pilot, early stop by development IIA and specificity; record all search trials and seeds. These are initial engineering defaults, not validated optimal settings. Select sites/rank/alpha on development, then freeze. The use of answer supervision is intentional for DAS discovery; prove generality with independent held-out recipients and selective interventions.

Important: a learned direction might steer an answer without isolating an abstract mechanism. Fit varied donor/recipient payloads, both visibility flip directions, multiple questions and unchanged-output controls. Avoid answer-position-only or token-specific shortcuts. For primary intervention validate all hypotheses within language before cross-language testing. Ablate or patch unrelated variables to check selectivity.

### 5.4 Causal validation gates

Proposed development thresholds:
- Within-language changed-case IIA >=70% and clearly above prespecified shams.
- Specificity >=90% on unaffected queries.
- Successful intervention on unseen names, answer codes and destinations, with both flip directions represented.
- No material dependence on copying donor answer; record recipient-vs-donor accuracy explicitly.

If gate fails, inspect alignment of semantic spans, layer indexing, model competence, activation gradient, patch dtype, counterfactual oracle, rank/site, address-pointer compatibility and controls. Do not proceed to interpret multilingual failures until a valid same-language intervention exists. If necessary, report the validated variable subset (e.g. visibility only).

## 6. Phase 3: cross-language transport, no tuning on test

For every selected intervention, evaluate:
1. **Matched within-target-language donor**: destination/model same as other conditions, positive control.
2. **Native cross-language donor**: identical trained English basis and raw residual coordinates; no language mapping.
3. **Mapped cross-language donor**: language-specific validated low-rank bases and a frozen orthogonal map between their coordinates.

For conditions 1 and 2 use a common frozen English-derived site/basis in primary runs, including FR→FR and ZH→ZH controls. If common basis does not work in the target, also fit an independent target-language basis on target fit worlds for diagnosis; label it separately, because it distinguishes failure of English alignment from failure of the hypothesized abstraction.

### 6.1 Mapped transport

Fit U_s and U_r independently on their permitted monolingual fit worlds and validate same-language causal effects. Build matched semantic-span activation pairs from independent, equivalent multilingual fit renderings (disjoint from DAS fit subset when practical, never locked test). Project into the validated coordinate spaces; center each coordinate matrix using fit means. Fit an orthogonal Procrustes map without answer-label loss. Use matching rank and semantic correspondence.

For row matrices X_s and X_r, perform SVD on X_s^T X_r = L S R^T, then Q = L R^T so X_s Q approximates X_r. For row-vector patching:

```text
h'_r = h_r + alpha * ((delta_s @ U_s) @ Q) @ U_r^T
```

With a shared basis and Q = identity this reduces to the native contrast patch. Centering offsets cancel in contrast differences. Freeze rank, fit transform and scale before locked evaluation. Document geometry fit residuals and same-language paraphrase ceiling. Compare against random orthogonal maps and shuffled matched spans. A map fitted directly to make multilingual answer predictions work would be a different experiment.

### 6.2 Competing causal abstractions and joint intervention signature

Implement oracle functions for the hypothesized mechanisms in addition to the ground-truth simulator. The visibility-gated retrieval oracle returns the most recent location observed by the queried agent. A recency-only oracle updates on every relevant move regardless of observation; a global-visibility shortcut ignores which agent/event has the observation flag. Construct **diagnostic worlds on which their predictions disagree**, such as two independent agents/events with opposite visibility, repeated moves, and distractors with matched recency. Hold out those compositions during DAS fitting.

For each validated subspace/intervention family, compare the full response vector over target and nuisance queries to each oracle. Measure IIA by hypothesis on the discriminative subset, not only average behavioral accuracy. Use the factorial destination × visibility design and jointly patched variables as a held-out test: agreement with the oracle on marginal swaps but not their interaction weakens an algorithmic-equivalence claim. Because selected semantic interventions might be non-additive, do not assume simple addition implements joint change; verify within-language joint interventions as a positive control and label any jointly optimized basis separately.

Perform cross-language intervention equivalence using identical high-level interventions and matched worlds: compare the response signature, not raw Euclidean alignment or attention-head IDs. Report whether differences survive separately validated language-specific alignments. This is the strongest evidence for a language-conditioned *operation*, as opposed to encoding mismatch, if different causal predictions are selected on held-out diagnostic worlds.

### 6.3 Matched evaluation

Run all six ordered EN/FR/ZH cross-language directions, with monolingual ceilings for each; extend to the independently chosen language(s) and report exact covered pairs. Run mixed context/query language conditions on selected matched paths. Scale up GPU resources if the tested matrix is scientifically necessary. For each recipient, compare donors matched on variable, flip direction, abstract role, task difficulty, site and donor competence. Record all exclusions. Main clean-conditioned IIA requires both donor pair and recipient to pass clean scoring as specified; provide unconditional results separately, with denominators and all behavioral errors. No cherry-picking donor success among many candidates after test.

Primary metric: IIA = fraction of changed-answer examples where patched prediction equals the causal simulator's expected counterfactual recipient answer. Report clean behavior and unchanged-answer cases separately.
- Transfer gap = matched within-target IIA minus cross-language IIA.
- Specificity = fraction of unaffected queries preserving clean answer (also report correctness); exclude vacuous controls explicitly and report denominators.
- Mean signed logit-margin shift toward oracle answer versus clean answer.
- Selectivity across targeted and wrong agents, objects, unrelated event/query.
- Per direction, variable, site, flip, length and template group.
- 95% cluster bootstrap CIs at latent-world level, paired across matched conditions. Use a prespecified 10 percentage-point noninferiority margin for cross vs within: upper one-sided 95% CI of (within − cross) <=0.10, plus high specificity. Report point estimates and denominators. Low sample size implies uncertainty, not equivalence.

Shams: same-value source, shuffled roles/source, wrong agent/object, unrelated subspace, equal-norm random direction, random map, output-only control, no-op identity. Match perturbation norms and compare effects. Test physical state and agent-specific beliefs for both visibility and destination changes.

Interpretation:
- High native IIA and specificity: compatible causal code at tested sites.
- Native low, independent map restores IIA: basis mismatch is a supported explanation, provided independent alignment/controls pass.
- Both low, monolingual validated: transport failure localized to tested sites/variables only; do not conclude different algorithms.
- Both low, weak monolingual IIA: uninterpretable failure of assay.
- High IIA with low specificity: nonselective steering, not evidence for binding.

## 7. Phase 4: explain the boundary

Use natural wrong-answer cases from the main distribution and matched successful renderings of the *same recipient world*. Intervene on intermediate visibility, agent/event binding, or query pointer rather than the correct answer. Predefine a small number of mechanisms and use matched correct/wrong controls.

| Candidate cause | Evidence to seek | Repair |
|---|---|---|
| Encoding | Incorrect/missing extractable visibility, weak event extraction | Supply verified intermediate visibility from matched successful rendering |
| Binding | Aggregate visibility correct, role-conditioned relation fails | Repair source reference for the correct agent/event; swap roles while holding visibility totals fixed |
| Routing/retrieval | Role-conditioned visibility accessible, queried belief wrong | Repair query reference or relevant attention edge to retrieve last observed state |
| Recency shortcut | Model uses latest physical rather than latest observed move | Contrast unseen recent move vs observed earlier move; reverse textual order with chronology preserved |
| Coordinate mismatch | Within-language causal fit succeeds, native cross-language fails | Independent mapped patch restores selective effect |

These predictions are not uniquely identifying by themselves. Downstream repairs can bypass upstream failures. Triangulate: probe evidence, causal swaps (sufficiency), targeted ablations (necessity), counterfactual signatures, role/physical controls, independent map.

Use path patching/attention-edge ablation only on a small set of candidates suggested by the localization stage and the released lookback implementation. For paired reference/address changes, test both single and joint patches. Test native and mapped interventions on held-out templates and longer histories. Derive a simple predictor of held-out failure from the diagnosed mechanism (e.g. last observed vs latest physical, binding transport score), compare against recency, lexical overlap, token count and baseline difficulty predictors. Quantify error rescue and introduced errors, with specificity.

If transfer is uniformly strong, do not manufacture a failure. Characterize robustness and a defined boundary via repeated moves, held-out compositions, paraphrases and context/query language switching. Replicate the core validated intervention in a second independently pretrained competent model family. Validate model-specific sites/bases and behavior before comparing; do not require the same layer index, rank, neurons, or attention head identity. Report any discrepancy between families rather than averaging it away. Use a larger checkpoint and larger GPU(s) if needed to perform a meaningful independent confirmation.

### 7.1 External validity and development

**External validity (confirmatory):** independently render a small subset of established ToM tasks or manually validated naturalistic vignettes, with event/role variables and causal interventions annotated. Prefer examples from CausalToM or ToMi/FANToM where observation and resulting belief are determinate. Do not generate ambiguous social judgments or claim that simulated location tracking captures all ToM. Freeze the discovered mechanism and fitting policy; evaluate whether predicted intervention signatures generalize beyond the synthetic generator. A held-out generator family with temporally different syntax and event semantics is another strong test. Include the non-social stale-information control to determine whether the mechanism is epistemic-specific.

**Developmental study (high-upside conditional extension):** ask whether shared lexical semantics, role-bound variables, and causal transport emerge at distinct stages of pretraining. Screen publicly available checkpoints with a single verified training lineage, including Copy First, Translate Later (1.67B) and Apertus if appropriate; do not assume requested checkpoints exist or that the final base checkpoint is competent. Start by testing final base checkpoint and verify that multiple intermediate checkpoints achieve clean competence and valid within-language IIA. If so, select 6–12+ checkpoints sampled by training tokens, denser around competence transitions; evaluate lexical concept patching, cross-language primitive/bound-role probes, within-language causal IIA, and native/mapped cross-language IIA on the same worlds. Refit each checkpoint's bases on fit data and evaluate fixed held-out splits; compare validated effects, not raw basis coordinates across training. Plot confidence intervals and relate timing to competence, avoiding causal claims about training language exposure. If competence is absent or the trajectory is unidentifiable, do not force a developmental paper. Use larger GPU resources or parallel checkpoint jobs as appropriate; this study is conditional on identifiability, not on the L40S budget.

A clean developmental dissociation would support the proposed difference between lexical alignment and shared compositional computation, while a simultaneous emergence result would challenge that hypothesis. It is valuable if it adds explanatory evidence, not simply another series of heatmaps.

## 8. Acceptance tests and checkpoints

Implement CPU tests before GPU work:
- Oracle replay, visibility × destination, unchanged other agent/object, later observation overriding earlier change.
- Determinism under seeds, split disjointness, donor/recipient disjoint names/payloads/codes, semantic span and label alignment.
- For any orthonormal U, projection replacement yields U^T h'_r = U^T h_s; orthogonal recipient component unchanged; identity and zero contrast are exact or within dtype tolerance. Include a 2D numerical test.
- Contrast patch, mapped patch, Procrustes synthetic recovery and shuffled-map negative test.
- Hook cleanup and exact no-op forward parity (within numerical tolerance); correct positions with padding/batched prompts.
- Gradient flows to A (nonzero under a nontrivial example); no gradient or update on model weights; donor tensors detached.
- Metrics computed from toy records with known IIA, specificity, pairing and clustered denominators.
- Refuse fit operations on locked test world IDs; resumable shards yield identical IDs and no duplicates.

GPU milestones:
1. **Preflight:** model loads, short score and no-op patch agree, actual memory log.
2. **96-world behavioral pilot:** clean EN/FR/ZH tables; select capable model and language subset.
3. **Within-language reproduction:** demonstrate a selective causal effect on held-out development worlds. Show actual example-level predictions, not just mean loss.
4. **DAS smoke test:** rank 1/4, few fit batches, valid gradients, memory/speed; then select frozen intervention.
5. **Frozen evaluation:** matched within/native/mapped matrices plus shams, uncertainty and held-out effects.
6. **Diagnosis:** at least one validated failure/repair mechanism OR robust invariance boundary.
7. **Replication and generalization:** second independently pretrained competent model family plus held-out generator/naturalistic contrast, and a distinct language when qualified.
8. **Developmental extension:** only if a competent, accessible checkpoint lineage makes the question identifiable.

At each milestone write `runs/<run_id>/status.json` with inputs/config hashes, data counts, results paths, pass/fail and explanation. Do not overwrite prior runs.

## 9. Deliverables and prioritization

### First deliverable: pilot report before scaling

- Hardware/storage/throughput profile and actual peak VRAM for inference and DAS.
- Model, dataset counts, language validation examples, unit test results.
- Clean behavioral accuracy and pair consistency by language and question type.
- At least one full-residual within-language localization sanity example.
- A small DAS smoke run with loss, dev IIA, specificity and controls.
- Measured estimates of GPU-hours and storage for the next phase, using observed throughput rather than guessed deadlines.
- Exact next command and decision gate.

### Main artifacts

- Data manifest and generator, frozen configuration and git revision.
- `behavior.csv`, `probe_metrics.parquet`, `interventions.parquet` (one row per world/query/condition with IDs, expected and actual answer, probabilities, site/rank, clean condition, patch norm).
- Learned bases and maps as versioned small tensors, fit manifests and seeds.
- `transport_summary.csv` with language-direction IIA, gap, confidence interval, specificity, N and sham values.
- `diagnosis.csv` with pre/post repair predictions, controls, failure classification evidence and held-out prediction results.
- Markdown research report, a causal transport matrix plot, probe plots, joint intervention signature with competing causal model performance, one mechanistic failure/repair or invariance-boundary figure, independent model-family comparison, and optional checkpoint trajectory.
- Honest limitations list and instructions to reproduce from a fresh environment.

**Scientific priority (not GPU-limited):** valid causal assay → compositional and selective native/mapped transport → decisive comparison of alternative causal computations → held-out prediction/repair or strong invariance boundary → independent model-family replication and controlled language diversity → external validity → developmental extension if identifiable. Spend compute on tests that could disconfirm the claim, not indiscriminate layer, rank, or language sweeps. Before claiming paper readiness, explicitly show the evidence for the three separate claims (semantic alignment, native/mapped code compatibility, and causal abstraction agreement) and which alternatives remain unruled out.

**Start now:** create repo and CPU simulator/tests; profile the actual L40S; complete the 96-world pilot; then implement the first intervention. Do not launch the full confirmatory experiment until the preceding gates are satisfied. Then scale the hardware and sample allocation to the strongest feasible scientific tests, rather than to the pilot machine's capacity.
