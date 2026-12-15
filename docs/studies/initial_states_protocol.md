# Initial-state sweep: the frozen protocol

Configs in `configs/initial_states/`. **Question:** does the final sweep's picture hold
for other initial states? That picture is the effective JC model (g2 → 0) where the RWA
holds (g/ω = 0.01) and the full Rabi model (g2 ≈ 1) where it fails (g/ω = 1). The
states are |e,n⟩ and |g,n⟩ (n ≤ 3) and coherent |g,α⟩ and |e,α⟩ (α = 0.5, 1, 2), plus
|e,0⟩ itself, rerun under the same protocol.

This document fixes the protocol **before** the runs. It was written after the pilots
listed below, all on seeds 100–109. Those pilots served as tuning, so the reported
runs use fresh seeds. Nothing in the protocol changes after the results are seen. A
state or coupling where it fails is reported as a failure, not fixed with new
settings.

## Why the final sweep's recipe is not reused as is

Pilots with the final sweep's recipe (seeds 100–109; JC data unless stated):

- Coherent states, 50k epochs: g1 recovered on 13/32 runs, on 0/8 for α = 2. The code
  of the final sweep gives the same failures on the same seeds (6/6), so the faster
  Hamiltonian action used here is not the cause.
- A growing time window fixes |g, α = 1⟩ (8/8 runs) and |e, α = 1⟩ (4/4).
- Rabi data at g/ω = 1 with the window alone: 0/8 for |g, α = 1⟩ (g1 0.67–0.82,
  g2 0.71–0.76). With the window and a 5× weight on the ODE loss: 4/4 (g1, g2 ≥ 0.994).
- That 5× weight shifts the switch. For |g, α = 1⟩ with Rabi data at g/ω = 0.1, the
  window with weight 1 gives g2 = 0.97–0.98 from both starts (4/4). With weight 5 the
  g2 ≈ 1 start ends at 0.92, 0.05, 0.12, 0.43 and the 0.05 start at 0 (4/4), and the
  data loss is 4–7× higher. For |e,0⟩ at g/ω = 0.1, weight 5 gives g2 = 0 on 8/8
  runs (the final sweep: 3/10 seeds at g2 ≈ 1).
- On those runs the lowest total (unweighted) loss picks weight 1 at g/ω = 0.1
  (5.3–5.8e-3 against 6.2–15e-3) and weight 5 at g/ω = 1 (9.1–9.5e-3 against
  13–14e-3). In both cases that is the run with the right g2. This rule was found after
  seeing these runs, which is one more reason for fresh seeds.
- |g, α = 2⟩ at g/ω = 1 on t ∈ [0, 5π] (through the first revival) failed in every
  variant tried. Settings tuned for it (other window schedules, field dimensions) are
  **not** part of the protocol; α = 2 uses [0, 2π] like every other state (next section).

The two changes kept are generic: a growing window is standard PINN training (it
fits early times before late ones), and choosing among several runs by the lowest total
loss extends the final sweep's two-start rule. Neither uses the true couplings.

## Choice of the α range

Before fixing the states, the protocol below (unchanged, t ∈ [0, 2π]) was run at its
hardest points for α > 1, on seeds 100–101, to avoid paying for a state known to fail.
This chooses the scope, not the training settings. The selected run of each seed:

| state | g/ω | Rabi data (true g2 = 1): g1, g2 | JC data (true g2 = 0): g2 |
|---|---|---|---|
| \|g, α = 1.25⟩ | 1 | 0.997, 0.993 | 0.000 |
| \|g, α = 1.5⟩ | 1 | 0.994–0.995, 0.990–0.992 | 0.000 |
| \|g, α = 1.75⟩ | 1 | 0.989–0.990, 0.985–0.987 | 0.001 |
| \|g, α = 2⟩ | 1 | 0.977, 0.968 | 0.001–0.002 |
| \|e, α = 2⟩ | 1 | 0.975–0.980, 0.957–0.967 | 0.002 |
| \|g, α = 2⟩ | 0.01 | g2 0.000 | 0.000 |
| \|e, α = 2⟩ | 0.01 | g2 0.000 | 0.000 |

All 28 selections are right. With Rabi data at g/ω = 1 only the 5× candidates reach the
truth (weight 1 stalls at g1 ≈ 0.65–0.80, g2 ≈ 0.6–0.7), and the selection picks them on
every seed. With JC data every candidate gives g2 ≈ 0. One 5× candidate at g/ω = 0.01
collapsed (g1 = g2 = 0, data loss 0.13); the selection discards it. The accuracy at
g/ω = 1 falls with α: at α = 2, g2 is 0.957–0.968, close to the 0.05 criterion. So
α = 2 stays in, on [0, 2π] like the other states. The window then shows the collapse but
not the revival (at t ≈ 4π for α = 2).

The α = 2 runs were repeated with the code the sweep runs with (batched training, PR
#26), which changes the arithmetic but not the method. Every seed's selected couplings
agree with the earlier ones to the third decimal (e.g. |e, α = 2⟩, Rabi data, g/ω = 1:
g2 = 0.958 and 0.967 against 0.957 and 0.967); the selection sometimes picks another of
the near-equal candidates. The same 5× candidate collapsed and was discarded.

## The protocol

Same for every state, coupling and data model:

- **Model and data:** the final sweep's settings: `rabi2_ip`, abs positivity with the
  softplus start, input 10t, ODE mean reduction, lr 1e-3, [100, 100, 100] sine network,
  g1 = 1, ωc = ωa = ω. Data are noiseless ⟨a†a⟩ and ⟨σ+σ−⟩. Rabi data have g2 = 1 and
  JC data g2 = 0.
- **Couplings:** ω = 100, 20, 15, 10, 7, 5, 2, 1 (g/ω = 0.01 … 1). Training runs for
  150k epochs at ω = 15, 10, 7, 1 and 50k elsewhere.
- **Time grid:** t ∈ [0, 2π] for every state, with the final sweep's grids (500 points,
  2001 at ω = 100). Field dimensions keep the error of the simulated observables below
  1e-4 at each ω; they were set for simulation accuracy, not training.
- **Growing window:** `window_start: 0.1`, `window_epochs: 25000`. The losses see the
  first 10% of the grid at epoch 0, widening linearly to the whole grid at epoch 25k.
  Every config uses these values, α = 2 included.
- **Four candidates per seed:** g2 started near 1 (softplus draw) or at 0.05
  (`coupling_init`), each with ODE weight 1 or 5 (`loss_weights: {ode: 5.0}`). Names:
  `states_<state>_<data>_w<ω>`, `…_init005`, `…_ode5`, `…_init005_ode5`.
- **Selection:** per seed, the candidate with the lowest total loss: the sum of the
  unweighted loss terms, each averaged over the last 1k epochs
  (`pinn_jc.sweep.select_starts`; `scripts/make_sweep_figure.py --prefix states_<state>`).
- **Seeds:** 110–119.
- **States:** `e0` |e,0⟩, `g0` |g,0⟩, `e1`, `g1`, `e2`, `g2`, `e3`, `g3`
  (|e,n⟩, |g,n⟩), `ea05`, `ga05`, `ea1`, `ga1`, `ea2`, `ga2` (|e,α⟩, |g,α⟩, α real).
  |g,0⟩ has no JC data (it is stationary under JC) and no runs at g/ω ≤ 0.05 (no
  visible dynamics).

## What is reported

For every state, data model and g/ω:

- the selected g2 and g1 of each seed, with the resolution band of
  `pinn_jc.sweep.resolution_band` (fit floor 2e-3), and the counts of seeds with
  |g2 − 1| < 0.05 and g2 < 0.05;
- which candidate each seed selected, so the share of the 5× runs is visible;
- fidelity and ⟨O⟩ MAE of the selected runs against the exact solution.

The main claim rests on the two ends (g/ω = 0.01 and 1) and on the JC-data control. In
the final sweep and in these pilots, the g/ω at which g2 switches on moved with the
training settings (seed, start, ODE weight, noise). It is therefore reported as
observed under this protocol, not as a physical threshold. As an ablation, the |e,0⟩
results are compared with the final sweep (`final_sweep.md`, the same model without
the window and the 5× candidates).

## Size

| | experiments | configs (× 4 candidates) | runs (× 10 seeds) |
|---|---|---|---|
| Rabi data | 13 states × 8 ω + `g0` × 6 ω = 110 | 440 | 4,400 |
| JC data | 13 states × 8 ω = 104 | 416 | 4,160 |
| total | 214 | 856 | 8,560 |

That is 860M epochs. With the seeds of each config trained as one batch (one thread per
config), it is about 650 core-hours on an M3 Pro core, from single-thread timings of
2.6–11.5 ms per run and epoch (`scripts/run_configs.py`, `epoch_cost`).

The sweep runs on the research group's Slurm cluster (AMD EPYC 7452, Zen 2), as a job
array of one config per task on one core and one thread, 16 tasks at a time
(`scripts/cluster.sh`), all from one commit. A benchmark on the full time grid
(window off, 16 configs spanning the sweep's grids, 16 tasks at once) gives a cluster
core q = 10.5 times slower than an M3 Pro core (median, range 9.5–11.4): about 6,900
core-hours, or 18 days on 16 cores. A shorter benchmark inside the growing window
(first 1,000 epochs, 10–14% of the grid) gave q = 6.7 and does not represent the sweep.
Two threads per task are 3% slower than one. The limit is memory bandwidth: a task
alone runs 2.2–2.4 times faster than with 8 tasks on one 8-core NUMA node, and with 4
per NUMA node 1.6–1.7 times faster, which would bring the sweep to about 11 days.
Peak memory
is 1.2 GB per task. Training saves a checkpoint every 15 minutes, so an outage costs
at most that per running task. An earlier AWS benchmark (hpc7a, Zen 4) gave q = 5.3.
The results take about 28 GB.

## Reproduce

```bash
uv run python scripts/run_configs.py configs/initial_states
uv run python scripts/make_sweep_figure.py --prefix states_ga1   # one state
```
