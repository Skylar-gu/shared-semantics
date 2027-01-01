# Reproducing the studies

[Project overview](README.md) · [Results and designs](reports/README.md) · [Decision log](context/experimental-decisions.md)

Use the repository root for these commands. The committed [evidence](reports/evidence/README.md) supports checking reported counts without downloading a model. Recomputing activations and logits requires the indicated checkpoints or local run archives. The commands below document the original dependencies and run names. When rerunning, choose fresh output IDs and update dependent readers together. Resume only a matching, incomplete manifest.

| Goal | Start here |
|---|---|
| Set up the environment and run the first study | [Pilot](#reproduce-the-pilot) and [output layout](#pilot-files) |
| Audit a prior run | [Archived pilot](#additional-development-and-audit-commands), [selectivity](#selectivity-follow-up), [December 31 checks](#december-31-audit-follow-up) |
| Reproduce Qwen prompt results | [Language screens](#mandarin-and-african-language-screens), [six languages](#six-language-prompt-study), [two moves](reports/two-move-icl.md) |
| Check the visibility edit | [Preference](reports/preference.md), [32 verbs and random rotations](reports/negation.md#scope-and-reproducibility), [unchanged answers and complementary components](reports/negation-margins.md#methods-and-checks) |
| Test changes in the wrong answer | [French, Mandarin and option order](#january-1-object-observer-and-order-checks) |
| Reproduce checkpoint and witness studies | [First checkpoints](#developmental-and-intervention-follow-ups), [localization](#part-2-pilot), [training series](#part-2-checkpoint-study), [original two-box panel](reports/bridge.md#reproduction-and-scope) |
| Review language evidence | [Translation checks](#review-of-kiswahili-hausa-and-yorùbá) and [review forms](reports/review/README.md) |

## Reproduce the pilot

From the repository root, use Python 3.12 and uv. The default configuration resolves the model and tokenizer at the pinned Hugging Face revision. A verified local snapshot can be selected with `QWEN_PATH`. The loader trusts that override, so verify its files against the revision first. No hosted inference API is needed.

```bash
uv sync --frozen
uv run --frozen pytest -q
scripts/run_pilot.sh pilot --out runs/reproduction
PYTHONPATH=src OMP_NUM_THREADS=2 uv run --frozen python -m shared_computation.probes runs/reproduction
scripts/run_pilot.sh diagnose --out runs/reproduction-diagnostics
scripts/run_pilot.sh clause --out runs/reproduction-clause
```

Run the GPU steps sequentially on a CUDA device with BF16 support. The measured pilot used an L40S. Set `CUDA_VISIBLE_DEVICES` to choose a device. The default wrapper sets cache directories unless already exported. Allow ~30 GB for weights plus environment, generated files and at least 10 GB of free storage before caching. Use a fresh output directory per experiment. Add `--resume` to the same GPU command to reuse completed shards with the same config, source hashes and input IDs. An interrupted reference run or unfinished rank restarts that unit. Use `--seed` to override the build and fit seed and `--config` to select a pilot YAML. Probe fitting is a separate CPU process. Its default seed is 30.

For CPU-only generation run `scripts/run_pilot.sh generate --out runs/data-check`. Add tokenizer validation with `scripts/run_pilot.sh validate-data --resume --out runs/data-check`. The full pilot combines preflight, benchmark, behavior, reproduce-causaltom, localize and fit-das. The latter two stages require behavior shards from the same run. The separate diagnose command runs two worked reference examples and bilingual-review-pending prompt checks. The clause command tests matched English full-rank contrasts. All use one-move pilot IDs only, including the exploratory extension of those IDs to two moves.

## Pilot files

- `runs/<id>/manifest.json`, `environment.json` and `status.json` identify inputs, runtime and milestones. A null pass flag denotes a descriptive measurement. Raw pilot output is ignored by Git.
- `worlds.json` contains both visibility histories per world. `renders.jsonl` contains user text and half-open Unicode character spans. `behavior.csv` includes chat offsets, token counts, zero-based unpadded semantic endpoints, code IDs, logits and raw valid-code probabilities. Left padding is reconstructed from each batch's maximum length. `scores/` has batch IDs and timings.
- `features/` stores BF16 observer features only. `probe_metrics.parquet` and the two heatmaps describe held-out decoding. `reference.jsonl`, `localize.json`, `dev_rank*.json` and `smoke.json` contain English intervention evidence. Diagnostic and clause outputs live under their own run directories.
- For future main data use `shared_computation.splits.build_split` and `visibility_pairs`. Use `generate.worlds` for exploratory draws only. Keep the locked test sealed until selection, translation verification and within-language controls pass.

## Additional development and audit commands

The fixed-span monolingual follow-up uses only the one-move subset of the development split. The reporting script reads the named pilot and within-language directories under the same root. The following commands assume the reproduction paths above.

```bash
scripts/run_pilot.sh within --out runs/reproduction-within
uv run --frozen python scripts/report.py runs --pilot reproduction --within reproduction-within
```

For the original run layout, aggregate intervals with `uv run --frozen python scripts/report.py runs`. The two independent historical checks require the archived JSON files. No historical Python code is imported or executed.

```bash
archive=/workspace/multilingual-develop-interp-results/2026-12-30_behaviour_pilot
uv run --frozen python scripts/audit_prior.py "$archive"
PYTHONPATH=src uv run --frozen python scripts/replay_handoff.py "$archive" --out runs/reproduction-replay
```

The versioned [evidence directory](reports/evidence/) holds small summaries and probe outputs. Example-level results and cached vectors stay under `runs/`. The original pilot preceded formatting and additions to the CLI. Its manifest records the original source hashes, so use a fresh directory for reproduction with the current source.

## Selectivity follow-up

See [the follow-up report](reports/selectivity.md) and [stationary-object audit](reports/specificity-audit.md). These commands reproduce the development experiments on one GPU. Choose a new root. Use the same root for the analysis block. The independent audit reads the earlier `within` run.

```bash
export PYTHONPATH=src
root=runs/selectivity-reproduction
scripts/run_selective.sh --out "$root/first"
scripts/run_selective.sh --binding --bases "$root/first" --out "$root/binding"
scripts/run_selective.sh --protect-all --paraphrase --out "$root/protected"
.venv/bin/python -m shared_computation.cues --out "$root/cues"
scripts/run_selective.sh --equalize --bases "$root/protected" --out "$root/norm"
```

The `--binding` and `--equalize` commands read frozen local bases produced in preceding steps. The fit reads only the 64 selected one-move fit worlds. Development evaluation is separate. No locked IDs are needed. All model commands accept `--seed`, `--config`, `--out` and `--resume`. Changing source hashes requires a separate directory. Completed bases and example shards are reused on resume. An interrupted basis restarts its 32 updates. The initial local runs used `runs/selective`, `runs/binding`, `runs/protected`, `runs/cues` and `runs/equalized`.

```bash
mkdir -p "$root/evidence"
.venv/bin/python scripts/audit_specificity.py runs/within
.venv/bin/python scripts/selectivity_report.py "$root/first"
.venv/bin/python scripts/selectivity_report.py "$root/protected"
.venv/bin/python scripts/compare_fits.py "$root/first" "$root/protected" > "$root/evidence/fit-comparison.json"
.venv/bin/python scripts/transfer_checks.py "$root/binding" event1 event2 > "$root/evidence/binding.json"
.venv/bin/python scripts/transfer_checks.py "$root/protected" eval paraphrase > "$root/evidence/protected.json"
.venv/bin/python scripts/wording_gap.py "$root/protected" > "$root/evidence/wording-gap.json"
.venv/bin/python scripts/cue_effects.py "$root/cues" > "$root/evidence/cue-effects.json"
.venv/bin/python scripts/norm_report.py "$root/protected" "$root/norm" > "$root/evidence/norms.json"
.venv/bin/python scripts/plot_selectivity.py "$root/evidence"
```

## Mandarin and African-language screens

Read the [development report](reports/languages.md), [Mandarin audit](reports/mandarin-review.md), [African-language design](reports/african-language-design.md) and [independent review forms](reports/review/README.md). These exploratory evaluations use local Qwen inference. First execution downloads pinned ToMBench and Belebele files into the ignored `data/external/` directory and checks [their digests](configs/external.sha256). The report step also checks these inputs. Run sequentially after setup.

```bash
export PYTHONPATH=src
uv run --frozen python -m shared_computation.language_screen --out runs/languages-repeat
uv run --frozen python experiments/answer_format.py --out runs/format-repeat
uv run --frozen python experiments/reminders.py --out runs/reminders-repeat
uv run --frozen python experiments/language_report.py runs/languages-repeat runs/format-repeat runs/reminders-repeat --out results/language-summary
uv run --frozen python experiments/review_sheet.py --out results/review
```

Use a new folder for each GPU run or add `--resume` for the same manifest. A complete local model snapshot can be selected with `QWEN_PATH`. The external files must already be present for a fully offline run.

## Historical development queue

The [study queue](scripts/continue_study.sh) runs one model at a time on this host. It waits for the current transport process and resumes it from verified shards if interrupted. A successful stage creates a marker in `runs/study-queue/`. A failed stage leaves its log and does not block independent measurements. Track progress in the local file `runs/study-queue/progress.log` and [the automatic results page](reports/queue-results.md). The page is refreshed by the final collection step. Use `tmux ls` to check the session. If the machine itself restarts, the Apertus snapshot must be staged again in temporary storage before resuming the queue.

```bash
tail -n 25 runs/study-queue/progress.log
# Restart a stopped queue on this host, reusing completion markers
tmux new-session -d -s belief-study -c "$PWD" 'bash scripts/continue_study.sh'
```

The queue assumes the verified Qwen snapshot, the earlier protected bases, the completed calibration and behavior runs, and the two staged model snapshots. See [replication readiness](reports/replication-readiness.md) for staging. The calibration and behavior inputs were produced with these commands.

```bash
export PYTHONPATH=src QWEN_PATH=/root/models/Qwen2.5-14B-Instruct HF_HUB_OFFLINE=1
uv run --frozen python experiments/calibration.py --out runs/calibration
uv run --frozen python experiments/followup.py behavior --out runs/behavior-followup
```

The [calibration table](reports/evidence/iteration/calibration.csv), [Kiswahili comparisons](reports/evidence/iteration/swahili-effects.csv), [three-move diagnostic](reports/oracle-design.md), [relational probes](reports/relational-design.md) and [joint intervention design](reports/factorial-design.md) use development or pilot data. There is no automatic transition to locked evaluation.

## Developmental and intervention follow-ups

Read [the checkpoint and two-witness report](reports/development.md) alongside [the intervention controls](reports/iteration.md). The [checkpoint inventory](reports/developmental-candidates.md) records the exact pretraining revisions. The [decoding protocol](reports/proposal-probes.md) states the English fit and held-out comparisons.

For a new run, stage the three models with network access before switching to local inference. Staging uses about 44 GiB of shared memory on this host. The analysis commands below use the original run names. Preserve existing runs when repeating an experiment.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=2 RAYON_NUM_THREADS=2
uv run --frozen python -m experiments.apertus stage
uv run --frozen python -m experiments.stage_early stage
uv run --frozen python -m experiments.stage_bloom stage
export HF_HUB_OFFLINE=1
bash scripts/run_proposal.sh apertus early bloom
uv run --frozen python -m experiments.proposal_analysis --bloom
for ckpt in apertus early; do
    uv run --frozen python -m experiments.proposal_exchange "$ckpt" --out "runs/exchange-$ckpt"
    uv run --frozen python -m experiments.proposal_witness "$ckpt" --out "runs/witness-$ckpt"
done
uv run --frozen python -m experiments.proposal_verify
```

With the earlier queue, calibration, transport and mechanism runs present, obtain the intervention controls, then regenerate the figures and tables.

```bash
export PYTHONPATH=src QWEN_PATH=/root/models/Qwen2.5-14B-Instruct HF_HUB_OFFLINE=1
uv run --frozen python experiments/signed_control.py --out runs/signed
uv run --frozen python experiments/destination_timing.py --out runs/destination-timing
uv run --frozen python experiments/nemo_causal.py --out runs/nemo-causal
uv run --frozen python experiments/kiswahili_cross.py --out runs/kiswahili-cross
uv run --frozen python experiments/iteration_report.py signed timing
uv run --frozen python -m experiments.development_report
```

## Six-language prompt study

See the [paired confirmation, literature reviews and reproduction commands](reports/prompt-study.md). See the [six monolingual conditions](reports/monolingual-prompts.md) for the comparison with and without worked examples. Independent [fluent review](reports/prompt-review-sheet.md) is pending.

## Part 2 pilot

[Strength and localization results](reports/part2-pilot.md) cover the Apertus 15T observer readout, Qwen common and remaining components, and a two-witness assignment swap. These exploratory runs reuse the previous Apertus and Qwen artifacts above. The new two-witness pilot has its own synthetic identity splits.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=2 RAYON_NUM_THREADS=2 HF_HUB_OFFLINE=1
export QWEN_PATH=/root/models/Qwen2.5-14B-Instruct
uv run --frozen python -m experiments.part2 --out runs/part2-15t --validate
bash scripts/run_part2.sh gain components part2 qwen-gain one-clause donor-check
uv run --frozen python -m experiments.part2_read runs/part2-15t
uv run --frozen python -m experiments.part2_report gain components localize clause donor-check
```

The Part 2 queue waits for available GPU memory on device 0, logs stages in `runs/part2-logs/` and supports resuming identical manifests. It requires the staged local 15T snapshot, the earlier proposal and exchange runs, frozen Qwen bases, calibration files and a GPU with at least 42,000 MiB free as configured for this host. Use the individual Python entry points with new output directories when changing the fit, data or intervention.

## Part 2 checkpoint study

The [December 31 report](reports/part2-series.md) separates four shared coordinates, a single fixed signed vector and a single translated donor. The Apertus runs keep one-witness access separate from two-witness assignment and belief. Commands use fresh run folders and verified local weights. The 15T and 210B anchors use their original snapshot directories. One temporary slot holds an intermediate age. Run one GPU job at a time on a 45 GB card.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=2 RAYON_NUM_THREADS=2 HF_HUB_OFFLINE=1
uv run --frozen python experiments/common_donor.py --out runs/common-donor --cpu-check
uv run --frozen python experiments/common_donor.py --out runs/common-donor
uv run --frozen python scripts/audit_common_donor.py
uv run --frozen python -m experiments.role_panel --out runs/role-panel-15t-v1
uv run --frozen python -m experiments.stage_grid stage 4200
uv run --frozen python -m experiments.training_series --age 4200 --validate
uv run --frozen python -m experiments.apertus_transfer --age 4200 --out runs/transfer-4200
uv run --frozen python -m experiments.training_series --age 4200 --out runs/series-4200
uv run --frozen python scripts/audit_apertus_transfer.py runs/transfer-4200
```

The staging command needs network access. After the 4.200T readers exit, `uv run --frozen python -m experiments.stage_grid stage 10172 --replace 4200` rotates only the staging slot. It rechecks ownership, hashes, age and expected files first. Each revision has its own archived metadata. Repeat both experiment commands with the corresponding age and fresh output IDs. For 11852 and 13952, run `uv run --frozen python -m experiments.regular_transfer --age 11852` with the appropriate age before rotating that slot. This completes any missing translations that pass both ordinary-question local screens. The supplement reads the saved parent files, preserving the original intervention and masks. For the two anchor runs substitute `15000` and `210` without using the slot. The readout checks use the earlier `runs/part2-15t` panel hashes, prediction records and reviewed probe counts.

```bash
uv run --frozen python -m experiments.regular_localize --out runs/regular-localize
uv run --frozen python -m experiments.apertus_codes --out runs/apertus-codes
uv run --frozen python -m experiments.role_local --out runs/role-local-15t-v1
uv run --frozen python scripts/audit_apertus_transfer.py
uv run --frozen python scripts/audit_regular_transfer.py 11852 13952
uv run --frozen python -m experiments.transfer_report 210 4200 10172 11852 13952 15000 --out reports/evidence/dec31
uv run --frozen python -m experiments.regular_report 210 4200 10172 11852 13952 15000 --codes
uv run --frozen python -m experiments.series_report 210 4200 10172 11852 13952 15000 --out reports/evidence/dec31
```

## Review of Kiswahili, Hausa and Yorùbá

The [language audit](reports/african-prompt-audit.md) covers blind machine readings, lexical sources, translation quality and back-translation. Human review is pending. Recounting uses the frozen readings in the repository. Use a fresh output directory to protect completed forms.

```bash
export PYTHONPATH=src:. OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
uv run --frozen python -m experiments.language_recount --out runs/recount-replay
uv run --frozen python -m experiments.stage_africomet
qe_lib=$(mktemp -d)
uv pip install --target "$qe_lib" --no-deps -r experiments/africomet-requirements.txt
PYTHONPATH="$qe_lib:src:." uv run --frozen python -m experiments.africomet_audit --out runs/africomet-replay
PYTHONPATH="$qe_lib:src:." uv run --frozen python -m experiments.africomet_audit --observer-panel --out runs/africomet-observer-replay
uv run --frozen python -m experiments.visibility_review runs/africomet-observer-replay/distinct.csv --out runs/observer-pairs-replay.csv
uv run --frozen python -m experiments.translation_check --out runs/nllb-replay
```

The staging and back-translation scripts fetch pinned public model files directly over the network. The CPU quality estimator uses a separate dependency directory for COMET and its older Transformers version. Allow 4 GiB free in shared memory for staging. The NLLB diagnostic is for noncommercial research and loads its weights in memory.

To reproduce the paired visibility check directly from the saved model scores, run `PYTHONPATH=src uv run --frozen python -m experiments.visibility_review reports/evidence/dec31/language/africomet-distinct.csv --out runs/visibility-replay.csv`.

## Two-move prompts, negation and training checkpoints

[Qwen worked examples and repeated questions](reports/two-move-icl.md) reproduces the historical color scoring and checks full Mandarin responses separately. [Single donors, polarity controls and the Apertus two-box trajectory](reports/bridge.md) distinguishes the original 96 histories from the newer transfer and witness panels. Both reports include reproduction commands.

## December 31 audit follow-up

The [audit follow-up](reports/audit-fixes.md) links the ten findings to evidence and regression tests. Run from the repository root with the archived parents in place. The commands below use the original run IDs to show dependencies. Use a fresh workspace for an exact replay, or change output IDs together with the corresponding reader paths. Keep the 11.852T checkpoint staged for the first command. The 15T endpoint and Qwen use separate local snapshots.

```bash
export PYTHONPATH=src:. QWEN_PATH=/root/models/Qwen2.5-14B-Instruct HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2
uv run --frozen python -m experiments.apertus_map_controls --age 11852 --out runs/apertus-controls-11852-v1
uv run --frozen python -m experiments.apertus_map_controls --age 15000 --out runs/apertus-controls-15000-v1
uv run --frozen python scripts/audit_map_controls.py 11852 15000
uv run --frozen python -m experiments.role_viewpoint --out runs/role-viewpoint-15t-v1
uv run --frozen python -m experiments.role_viewpoint --literal --out runs/role-literal-15t-v1
uv run --frozen python scripts/audit_role_panel.py runs/role-viewpoint-15t-v1
uv run --frozen python scripts/audit_role_panel.py runs/role-literal-15t-v1
uv run --frozen python -m experiments.role_donor --out runs/role-donor-15t-v1
uv run --frozen python scripts/audit_role_donor.py runs/role-donor-15t-v1 --out runs/role-donor-recount
uv run --frozen python experiments/polarity.py --version 2 --out runs/polarity-corrected-v2
uv run --frozen python -m experiments.polarity_recount runs/polarity-corrected-v2
uv run --frozen python scripts/audit_polarity_pair.py --out runs/polarity-pair.csv
uv run --frozen python -m experiments.qwen_ablation --out runs/qwen-ablation-v1
uv run --frozen python -m experiments.qwen_ablation_report runs/qwen-ablation-v1 --out runs/qwen-ablation-report
uv run --frozen python experiments/qwen_holdout.py --cpu-check --out runs/qwen-holdout-a100-v1
uv run --frozen python experiments/qwen_holdout.py --out runs/qwen-holdout-a100-v1
uv run --frozen python scripts/audit_qwen_holdout.py runs/qwen-holdout-a100-v1
uv run --frozen python scripts/qwen_holdout_split.py runs/qwen-holdout-a100-v1 --out runs/qwen-holdout-split-v1
uv run --frozen python scripts/qwen_holdout_controls.py runs/qwen-holdout-a100-v1 runs/qwen-holdout-split-v1 --out runs/qwen-holdout-controls-v1.csv
uv run --frozen python -m pytest -q
```

The Qwen transfer decision uses the separate 48-history halves. The pooled table is descriptive. The [competing rules report](reports/audit-controls.md) covers the historical recount. [Review materials](reports/review/README.md) include both French forms and their separate keys.

## January 1 object, observer and order checks

[The 15 French examples](reports/french-15.md) include all prompts and before-and-after answers from the original validation run. The [matched follow-up](reports/french-binding.md) varies the two object names, the observer's name and whether the destination already contains the other object. It compares three donor languages and a fixed signed vector on the same French questions. [Reproduction commands](reports/french-binding.md#reproduction) use the saved A100 axes and an independent audit.

The [recipient-language study](reports/recipient-binding.md) extends the same layouts to English and Mandarin. It tests agreement on individual mistakes, controls for option order and repeated box labels, and measures how swapping donor edit lengths changes Mandarin results. The [commands and audits](reports/recipient-binding.md#verification-and-reproduction) use the saved development panels.

[The six-order study](reports/order-consistency.md) compares the effect of translation with reordering the same letter–box choices. It separates repairs from new errors and tests averaging the answer scores and moving the question. The [reproduction commands](reports/order-consistency.md#reproduction) cover both GPU runs and the independent scoring audit.
