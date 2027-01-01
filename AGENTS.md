# Working in this repository

Read [the research spec](context/research-spec.md) and [experimental decisions](context/experimental-decisions.md) before changing an experiment.

- Keep reusable Python code in `src/`.
- Put experiment scripts and configurations in `experiments/`.
- Write generated outputs to `results/`. Git ignores these outputs.
- Record design choices and their rationale in `context/experimental-decisions.md`.

Use `uv sync` to set up the Python 3.12 environment and `uv run` to run project commands.

Read [the coding specification](context/coding-agent-spec-dec30.md) and [pilot report](reports/pilot.md) and [selectivity follow-up](reports/selectivity.md) before scaling. Use `runs/<id>/` for versioned experiment outputs and `reports/` for reviewed summaries. Use the independent audit script to check historical results. Preserve every run and report the changed-pair denominator. Keep pilot and main worlds separate.
