# Input scale: supervised test and protocol of the PINN runs

**Question:** in the initial-state sweep the PINN returns the JC model (g2 = 0) from Rabi
data that contradict it, most clearly from coherent states at g/ω = 0.05 and 0.067. Is
spectral bias the cause, and does a larger `model.input_scale` s remove it? The sweep used
s = 10, chosen at ω = 5, for every ω.

The results of Parts 2 and 3 are in [input_scale.md](input_scale.md).

Part 1 is done. Part 2 fixes the PINN runs, their predictions and their criteria **before**
any of them has run. Part 3, added after Part 2, does the same for one extension.

## Part 1: can the network represent the dynamics?

The PINN's network, fitted directly to the exact trajectories without physics or
couplings (diagnostic B of `g2_bias.md`): 20k epochs, lr 1e-3, seeds 100–102, medians.
`scripts/input_scale_fit.py`, 180 fits.

MAE of dψ/dt for the Rabi trajectory; in brackets, its ratio to that for the JC trajectory
at the same s:

| state, ω | s = 3 | s = 10 | s = 20 | s = 40 | s = 80 |
|---|---|---|---|---|---|
| \|e,0⟩, 10 | 0.100 (102) | 0.005 (2.1) | 0.006 (1.1) | 0.016 (1.0) | 0.088 (0.9) |
| \|e,0⟩, 15 | 0.120 (131) | 0.016 (6.0) | 0.008 (1.3) | 0.017 (1.1) | 0.089 (1.2) |
| \|g, α = 0.5⟩, 15 | 0.175 (204) | 0.022 (8.7) | 0.008 (1.3) | 0.016 (1.1) | 0.062 (1.2) |
| \|g, α = 0.5⟩, 20 | 0.173 (201) | 0.102 (41) | 0.009 (1.6) | 0.017 (1.2) | 0.067 (1.3) |
| \|g, α = 1⟩, 15 | 0.193 (212) | 0.026 (9.5) | 0.009 (1.4) | 0.017 (1.0) | 0.054 (1.1) |
| \|g, α = 1⟩, 20 | 0.191 (210) | 0.187 (67) | 0.011 (1.7) | 0.020 (1.2) | 0.054 (1.1) |

ODE loss of the fitted Rabi trajectory at g2 = 0 / at the true g2 = 1:

| state, ω | s = 10 | s = 20 | s = 40 |
|---|---|---|---|
| \|e,0⟩, 10 | 0.100 / 0.005 | 0.102 / 0.006 | 0.109 / 0.016 |
| \|e,0⟩, 15 | 0.126 / 0.016 | 0.123 / 0.008 | 0.131 / 0.017 |
| \|g, α = 0.5⟩, 15 | 0.172 / 0.022 | 0.172 / 0.008 | 0.176 / 0.016 |
| \|g, α = 0.5⟩, 20 | 0.129 / 0.103 | 0.171 / 0.009 | 0.175 / 0.017 |
| \|g, α = 1⟩, 15 | 0.192 / 0.026 | 0.191 / 0.009 | 0.194 / 0.017 |
| \|g, α = 1⟩, 20 | 0.034 / 0.185 | 0.190 / 0.011 | 0.194 / 0.020 |

- **ω = 20, s = 10: the network learns the fast dynamics late.** After 20k epochs the ODE
  loss for |g, α = 1⟩ is lower at the wrong g2 = 0, the signature of spectral bias in
  `g2_bias.md`; for |g, α = 0.5⟩ the two are close. It is a delay and not an inability:
  after 50k epochs, the length of the PINN runs at ω = 20, the truth has the lower ODE loss
  on all six fits (0.034–0.052 against 0.19 for α = 1, 0.017–0.026 against 0.17 for α = 0.5).
  The derivative error is then 0.034–0.052 and 0.017–0.026, still 2–5 times that of s = 20
  after 20k epochs.
- **ω = 15, s = 10: an intermediate case.** The truth has the lower ODE loss, but the Rabi
  trajectory has 6–10 times the error of the JC one.
- **ω = 10, s = 10: no deficit.** s = 20 does not improve |e,0⟩.
- **s = 20 is best, or within 20% of the best, for every Rabi trajectory.** The rule
  s ≈ Σ = 2ω suggested in `g2_bias.md` is not confirmed: at ω = 20, s = 20 beats s = Σ = 40.
- **A larger s has a price:** the error of the JC trajectory grows from 0.003 (s = 10) to
  0.006, 0.016 and 0.05–0.10 at s = 20, 40 and 80. s = 80 is not used further.

So at s = 10 the false JC models are not explained by a trajectory the network cannot
represent, as at s = 1 in `g2_bias.md`. The hypothesis left for Part 2 is weaker: the fast
dynamics come late and at a higher cost than the JC ones, and the PINN, which learns g2 at
the same time, has settled on g2 = 0 by then.

This test is necessary, not sufficient: s = 3 passed it at ω = 5 and the PINN still failed.

## Part 2: the PINN runs

Configs in `configs/input_scale/`, `scale<s>_<state>_<data>_w<ω>`: copies of those in
`configs/initial_states/` that differ in name, description and `input_scale` only.

- **Scales:** 20 and 40. The runs at s = 10 are those of the initial-state sweep.
- **Settings:** |g, α = 0.5⟩ and |g, α = 1⟩ at ω = 15 and 20; |e,0⟩ at ω = 10 and 15.
  With Rabi data all six gave the full model on 0/10 seeds at s = 10. The direct fit
  (`experiments/direct-fit`) recovers g2 = 1 in all six.
- **Data:** Rabi (g2 = 1) and JC (g2 = 0), noiseless.
- **Seeds, candidates, selection:** as in the sweep: 110–119, so that each seed is compared
  with itself at s = 10; four candidates; lowest unweighted total loss within one s.
- **Size:** 6 settings × 2 data × 2 scales × 4 candidates = 96 configs, 960 runs. Scaled
  from the cost of the sweep, about 420 core-hours: 26 h on 16 cores, the longest config 6 h.

### Predictions, if spectral bias is the cause

1. Coherent states, s = 20: the full model, in all four settings.
2. Coherent states, s = 40: also the full model. The absolute error is larger, but equal for
   the Rabi and JC trajectories, so nothing favours JC. If s = 40 fails where s = 20 works,
   the absolute error matters and not only the ratio.
3. |e,0⟩ at ω = 10: **still JC**, since s = 10 already represents that trajectory as well as s = 20. The start
   from |e,0⟩ has a second problem, the vanishing pull of the data near g2 = 0
   (`g2_start.md`), and the weakest signal.
4. |e,0⟩ at ω = 15: open. The representation improves twofold, but Δ is only 1.6 times the
   control's data loss.
5. JC data: g2 < 0.05 everywhere.

### Criteria

A setting **passes** if at least 8/10 seeds have |g2 − 1| < 0.05 and the median data loss is
at most 1.5 times that of its JC control at the same s. A control passes if at least 9/10
seeds have g2 < 0.05.

| Coherent settings that pass at s = 20 | Conclusion |
|---|---|
| 3 or 4 of 4, controls pass | Spectral bias is the main cause of the false JC models, and the input scale removes it |
| 1 or 2 of 4 | One cause among several |
| 0 of 4 | Not the cause at s = 10; the paper must say so (the result at s = 1, ω = 5 stands) |
| any, but a control fails | A larger s trades a false simplification for an invented term |

s = 40 is reported next to s = 20 with the same criteria and does not replace it. Nothing
is added or tuned after the results are seen; failures are reported as such. The three
|g, α = 1⟩ runs at ω = 15 that reached g2 = 0.83–0.91 at s = 10 count as failures there.

### What will be reported

Counts, g1 and g2 per seed; data loss, its ratio to the control and to Δ; ODE loss;
fidelity; the selected candidate; all of it at s = 10, 20 and 40.

### What the study cannot show

It changes the first layer's frequencies, which also changes the conditioning of the
training. A cure shows that the input scale is the remedy, and Part 1 supports the reason.
It does not test Fourier features, other architectures, or noisy data. s was chosen from
simulated trajectories of the full model, which in an experiment means simulating the
candidate models first; it uses no learned coupling.

## Outcome of Part 2 (2026-12-29)

All 960 runs finished at commit 8057fce. Seeds with |g2 − 1| < 0.05, Rabi data:

| state, ω | s = 10 | s = 20 | s = 40 |
|---|---|---|---|
| \|g, α = 0.5⟩, 15 | 0 | 9, pass | 10, pass |
| \|g, α = 1⟩, 15 | 0 | 10, pass | 10, pass |
| \|g, α = 0.5⟩, 20 | 0 | 0 | 0 |
| \|g, α = 1⟩, 20 | 0 | 0 | 0 |
| \|e,0⟩, 10 | 0 | 3 | 5 |
| \|e,0⟩, 15 | 0 | 0 | 0 |

**Verdict by the criteria above: 2 of 4 coherent settings pass at s = 20, one cause among
several.** Every control passes at s = 20; at s = 40 that of |e,0⟩ at ω = 15 fails (7/10,
g2 up to 0.09). Prediction 3 was wrong: |e,0⟩ at ω = 10 does change. The full report is
[input_scale.md](input_scale.md).

## Part 3: longer training at ω = 20

**Added after seeing the results of Part 2, and fixed before any of its runs.** It does not
change the verdict of Part 2 and is reported separately.

**Reason.** The two coherent settings that fail are at ω = 20, where the sweep trains for
50k epochs, against 150k at ω = 15. For |g, α = 1⟩, g2 of the selected starts was still
rising over the last 10% of the training on 10/10 seeds, at s = 20 (final g2 0.29–0.74) and
at s = 40 (0.72–0.84). For |g, α = 0.5⟩ it was rising at s = 40 from the start near 1, but
not at s = 20.

**Question:** do these failures come from the length of the training, from the input
scale, or from both?

**Runs:** `configs/input_scale_long/`, `long<s>_<state>_<data>_w20`: |g, α = 0.5⟩ and
|g, α = 1⟩ at ω = 20, 150k epochs, s = 10, 20 and 40, Rabi and JC data. Everything else is
as in Part 2, the 25k epochs of the growing window included. 48 configs, 480 runs, about
270 core-hours, 17 h on 16 cores. s = 10 is the control for the length alone.

**Criteria:** the pass rule of Part 2, for settings and controls. For each state:

| s = 10 | s = 20 | s = 40 | Conclusion for that state |
|---|---|---|---|
| pass | any | any | Longer training is enough |
| fail | pass | any | Both are needed: input scale and length |
| fail | fail | pass | As above, but only at the scale with the higher cost for JC data |
| fail | fail | fail | Another cause remains at ω = 20 |

A pass whose own JC control fails does not count.

**Predictions:** |g, α = 1⟩ passes at s = 20 and 40 and fails at s = 10. |g, α = 0.5⟩ fails at
s = 10 and 20; s = 40 is open.

**Stopping rule:** this is the last extension. If g2 is still moving after 150k epochs, it is
reported as not converged, and nothing is trained for longer.

## Outcome of Part 3 (2026-12-30)

All 480 runs finished at commit 27bc06f. No setting passes: **another cause remains at
ω = 20**, for both states. g2 stays at 0 at s = 10; it reaches 0.836–0.892 for
|g, α = 0.5⟩ at s = 40 and 0.906–0.938 for |g, α = 1⟩ at s = 20 and 40, still rising. Every
control passes. The prediction for |g, α = 1⟩ at s = 20 and 40 was wrong. See
[input_scale.md](input_scale.md).

## Reproducing

```bash
uv run python scripts/input_scale_fit.py --workers 10    # Part 1, 20 min on an M3 Pro
# the 50k-epoch check (only its Rabi fits at ω = 20 are quoted)
uv run python scripts/input_scale_fit.py --workers 10 --scales 10 --epochs 50000 --out saved_artifacts/figures/input_scale_fit_50k.json
scripts/cluster.sh up && scripts/cluster.sh submit configs/input_scale    # Part 2
scripts/cluster.sh submit configs/input_scale_long       # Part 3
uv run python scripts/make_sweep_figure.py --prefix scale20_ga1           # one state, one scale
```
