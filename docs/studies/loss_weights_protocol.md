# Residual weight and learning rate: protocol

**Status: frozen 2026-12-30, before any run of the study.** The commit that adds this file fixes
the design, the predictions and the criteria.

**Questions**

1. **Remedy.** At input scale s = 40 the PINN leaves the JC model in most settings, but g2 stays
   too low. Does a smaller ODE weight w, or a decaying learning rate, bring it to the truth?
2. **Reference.** At s = 10, the scale of the paper's sweeps, does a smaller w alone remove the
   false JC models?

The second answers an objection to the paper: that the bias comes from the loss weights
and not from the method.

## Why these changes: what the finished runs show

This design was chosen **after** seeing the runs of `input_scale.md`. They used w = 1 and 5.
Median g2 over ten seeds at s = 40, start near 1, Rabi data (true g2 = 1):

| state, ω | w = 5 | w = 1 |
|---|---|---|
| \|g, α = 0.5⟩, 15 | 0.40 | 0.96 |
| \|g, α = 1⟩, 15 | 0.78 | 0.97 |
| \|g, α = 0.5⟩, 20 (150k epochs) | 0.06 | 0.88 |
| \|g, α = 1⟩, 20 (150k epochs) | 0.01 | 0.92 |
| \|e,0⟩, 10 | 0.03 | 0.95 |
| \|e,0⟩, 15 | 0.01 | 0.16 |

A larger w lowers g2 in every setting. That w < 1 raises it further is an extrapolation: no
such weight was tried here. At s = 10, g2 = 0 on nearly every run for both weights, so there
the data give no hint.

- **Risk of a small w.** The couplings enter the loss only through the ODE term. With a small w
  the state can follow the data while the couplings are poorly determined. The JC controls
  and the condition on g1 test for this.
- **Decaying learning rate.** At s = 40 and ω = 20, g2 was still rising slowly after 150k epochs.
  A decay lowers the loss floor of Adam, but it can also freeze g2 on its way.

## Runs

`configs/loss_weights/`, named `s<s>_<arm>_<state>_<data>_w<ω>[_init005]`.

| Arm | Change against the baseline |
|---|---|
| `ode03` | w = 0.3 |
| `ode01` | w = 0.1 |
| `cos` | w = 1, learning rate 1e-3 → 1e-5 along a cosine over the 150k epochs |

- **Main part, `scale40/`:** all three arms at s = 40, for |g, α = 0.5⟩ and |g, α = 1⟩ at ω = 20,
  and |e,0⟩ at ω = 15 and 10. These are the settings that do not pass at s = 40 with w = 1.
  3 arms × 4 settings × 2 data × 2 starts = 48 configs, 480 runs.
- **Reference part, `scale10/`:** `ode01` only, at s = 10, for the two coherent states at ω = 15
  and 20. 16 configs, 160 runs.
- **Data:** Rabi (g2 = 1) and JC (g2 = 0, the control), noiseless.
- **Seeds:** 110–119, so that each seed is compared with itself in the baseline.
- **Candidates:** two per seed and arm, g2 started near 1 and at 0.05. Selection: lowest
  *unweighted* total loss, within one arm. We also report whether the weighted loss that was
  trained would select differently.
- **Length:** 150k epochs, with the 25k epochs of the growing window.
- **Cost:** the cost model rates the main part like `configs/input_scale_long`, planned at 270
  core-hours, and the reference part at a third of it. In total about 360 core-hours, 23 h on
  16 cores.

### Baselines (they exist and are not rerun)

The w = 1 candidates of `configs/input_scale/` and `configs/input_scale_long/` at s = 40, and at
s = 10 those of `configs/initial_states/` (ω = 15) and `configs/input_scale_long/` (ω = 20),
selected again among their two starts. Full model: |g2 − 1| < 0.05 and |g1 − 1| < 0.05.
"Ratio" is the median data loss over that of the control.

| s | state, ω | g2, Rabi data | full model | g2 > 0.5 | ratio | control g2 < 0.05 |
|---|---|---|---|---|---|---|
| 40 | \|g, α = 0.5⟩, 20 | 0.836–0.892 | 0/10 | 10/10 | 1.5 | 10/10 |
| 40 | \|g, α = 1⟩, 20 | 0.908–0.938 | 0/10 | 10/10 | 1.2 | 10/10 |
| 40 | \|e,0⟩, 15 | 0.000–0.300 | 0/10 | 0/10 | 1.7 | **7/10** |
| 40 | \|e,0⟩, 10 | 0.937–0.962 | 5/10 | 10/10 | 1.2 | 10/10 |
| 10 | \|g, α = 0.5⟩, 15 | 0.000 | 0/10 | 0/10 | 12 | 10/10 |
| 10 | \|g, α = 1⟩, 15 | 0.000–0.909 | 0/10 | 3/10 | 7.7 | 10/10 |
| 10 | \|g, α = 0.5⟩, 20 | 0.000 | 0/10 | 0/10 | 9.2 | 10/10 |
| 10 | \|g, α = 1⟩, 20 | 0.000 | 0/10 | 0/10 | 5.8 | 10/10 |

## Criteria

- A **setting passes** if at least 8/10 seeds find the full model and the median data loss is
  at most 1.5 times that of its JC control in the same arm.
- A **control passes** if at least 9/10 seeds have g2 < 0.05 and |g1 − 1| < 0.05.
- A setting whose own control fails does not count as a pass.

The condition on g1 is new against `input_scale_protocol.md`, because of the risk above.

**Main part**, each arm on its own:

| Settings that pass, of 4 | Conclusion |
|---|---|
| 3 or 4 | Candidate remedy, together with s = 40; goes to the confirmation |
| 1 or 2 | Partial remedy; goes to the confirmation for the settings that pass |
| 0 | Not a remedy. If g2 rises in all four, that is reported as a trend only |

**Reference part:**

| Settings that pass, of 4 | Consequence for the paper |
|---|---|
| 3 or 4 | The false JC models at s = 10 come from the loss weights: "belongs to the method" becomes "belongs to this training setup" |
| 1 or 2 | The weight is a further cause, next to spectral bias |
| 0 | A smaller weight alone is not enough at s = 10 |

All arms are reported together, whatever the outcome.

## Confirmation on new seeds

The design uses results already seen, and three arms give three chances. A remedy is therefore
claimed only after a repeat:

- **Which arm:** the one with most passes. Ties: more seeds with the full model over the four
  settings, then the smaller change (`ode03`, `ode01`, `cos`, in this order).
- **What:** its settings that passed, Rabi and JC data, seeds 120–129, everything else equal. At
  most 16 configs, about 90 core-hours.
- **Confirmed** settings pass the same criteria on the new seeds alone. Seeds are not pooled.
- If no setting passes in the main part, there is no confirmation run.

## Predictions

1. `ode03` and `ode01`: g2 rises above the baseline from both coherent states at ω = 20, and
   |g, α = 1⟩ passes in at least one of the two arms. |g, α = 0.5⟩ is open.
2. |e,0⟩ at ω = 10 passes with `ode03`. |e,0⟩ at ω = 15 fails in every arm: its signal is the
   weakest and its data are even in g2.
3. `cos`: g2 changes little, and neither coherent setting passes.
4. Controls: |e,0⟩ at ω = 15 may fail again. The others pass with `ode03`; `ode01` is open.
5. Reference part: at most one of four settings passes. At s = 10 the network learns the fast
   dynamics late (`input_scale_protocol.md`, Part 1), which the weight does not change.

## Stopping rule

No weight, rate, scale, seed or epoch is added after the results are seen, except the
confirmation above. Runs still moving at 150k epochs are reported as not converged.

## Not covered

- **The coherent states at ω = 15 with s = 40.** They pass already with w = 1; that a new arm
  keeps them is not tested, and the report must say so before recommending it in general.
- **L-BFGS.** It needs new code, and a smooth objective: the losses are mean absolute errors, so
  a fair test needs squared errors and its own Adam baseline (estimate: 250–350 core-hours).
  To be considered only if no arm passes; otherwise the paper names it as a limit.
- Noisy data, and weights adapted during training.

## Before launching

1. Push this branch: the cluster needs the commit.
2. Smoke-test one config per arm:

```bash
uv run python scripts/run_configs.py configs/loss_weights/scale40/s40_{ode03,ode01,cos}_ga1_rabi_w20.yaml configs/loss_weights/scale10/s10_ode01_ga1_rabi_w20.yaml --epochs 200 --seeds 110 111 --output saved_artifacts/smoke
```

3. Launch:

```bash
scripts/cluster.sh up experiments/loss-weights && scripts/cluster.sh submit configs/loss_weights
```

The confirmation uses the same configs with `--seeds 120 121 122 123 124 125 126 127 128 129`
and its own `--output`, so that the two sets of seeds stay apart.
