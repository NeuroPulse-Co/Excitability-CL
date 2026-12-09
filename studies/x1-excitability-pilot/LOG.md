<!-- Lab log for study `x1-excitability-pilot`. Newest entry first.
     Add an entry with `record.py log x1-excitability-pilot`; the format is in standards/RECORDS.md. -->

# 2026-12-09 — Study drafted after the literature sweep and novelty check; criteria await approval
Study: x1-excitability-pilot · Author: Dewmina Wijekoon · Host: laptop · Commit: none (repo not yet committed) · Runs: none

## Run
No runs. Literature sweep (three search agents) and a novelty check (one agent), recorded in the knowledge-base repo:
`gaps.md` and `hypotheses/H-excitability.md`.

## Findings
- **Novelty check: narrowed, not killed.**
  - Homeostatic per-neuron thresholds for plasticity already exist: Load Balancing Neurons, arXiv:2611.32691.
  - A single utility state for protection plus plasticity exists: UPGD, ICLR 2024.
  - Activation-based allocation with task boundaries exists: NISPA, ICML 2022.
  - Still open: linking through a transient excitability boost, allocation without task boundaries, and all of these in one mechanism.
- **Design change from the check.** A plain homeostat pulls heavily used units back to the setpoint, which fights protection. So EXC uses two variables:
  - a homeostatic threshold that acts only on plastic units;
  - a slow use trace that sets plasticity.
  This also fits Climer et al. 2025: more excitable cells are more stable.
- **Drafted** the success criterion: parts A1–A4 and B1–B2, plus the verdict rules. Status stays `planned` until the owner approves it.

## Next
- [ ] Owner approves or edits the success criterion. It is locked from then on.
- [ ] Implement `exccl` (layers, streams, baselines, metrics) with unit tests, on the laptop CPU.
- [ ] Check that the code for the baselines runs: UPGD, CBP, LBN Algorithm 1, HAT, EWC.
- [ ] Tuning runs (seeds 0 and 1), then confirmation runs (seeds 42–46) on the server.
