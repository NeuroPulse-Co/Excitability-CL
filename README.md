# Excitability-CL

Can one slow, self-regulating excitability state per unit let a deep network keep learning a stream of tasks? We want it to decide where each new task is learned, link related tasks, protect what is already in use, and stay able to learn, all without task labels, masks, resets or weight penalties. The idea comes from recent neuroscience. Excitable neurons are the ones recruited into a new memory. That excitability lingers, so memories formed close together in time share neurons. And excitability predicts how stable a neuron's code stays. The literature behind this, and the novelty check, are in [NeuroPulse-Co/knowledge-base](https://github.com/NeuroPulse-Co/knowledge-base) (`hypotheses/H-excitability.md`).

Part of **NeuroPulse**, a final-year research project on neuro-inspired continual learning. Project site: https://neuropulse-co.github.io · Organisation: https://github.com/NeuroPulse-Co

**Workstream:** W7 Excitability for continual learning (see [workstreams](https://github.com/NeuroPulse-Co/.github/blob/main/standards/workstreams.yaml))

## Studies

| Study | Question | Status | Owner |
|---|---|---|---|
| [`x1-excitability-pilot`](studies/x1-excitability-pilot/) | Does per-unit excitability match the best plasticity methods while forgetting less, and does it link related tasks? | planned | Dewmina Wijekoon |

## How to run

```bash
# setup (install the torch wheel that matches the GPU driver first)
pip install -e .[test] && pytest
# a recorded run (writes run.yaml + console.log under $NP_OUTPUTS)
uv run tools/record.py run x1-excitability-pilot --tag <tag> --seed 42 -- <command>
```

## How we keep records

We follow the [NeuroPulse record standard](https://github.com/NeuroPulse-Co/.github/blob/main/standards/RECORDS.md).
Each study in `studies/<id>/` has a `study.yaml`, a `LOG.md` and one `runs/<run-id>/run.yaml` per run.
`showcase/` holds the curated pages the project website publishes. `uv run tools/record.py check`
validates everything and also runs in CI.
