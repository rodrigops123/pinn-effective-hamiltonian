# Direct least-squares fit of (g1, g2)

**Question:** with two unknown constants and a cheap simulator, what does a classical fit
of the same data give, and does it find the full model where the PINN returns the JC
model? Code: `pinn_jc.direct_fit`, `scripts/direct_fit.py`; no neural network.

## Method

- **Model.** For every trial (g1, g2) the lab-frame Rabi Hamiltonian is diagonalised and
  ⟨a†a⟩, ⟨σ+σ−⟩ are computed on the PINN's time grid. The state is not a free function:
  it solves the Schrödinger equation exactly.
- **Data.** Those of the PINN runs: the first candidate config of every experiment in
  `configs/final/`, `configs/final_noise/` (same noise draws) and
  `configs/initial_states/`, 254 settings. The noiseless data are simulated again with the
  current solver tolerances (tightened in 837ba28, after the final sweep).
- **Fit.** Sum of squared residuals over (g1, g2) ≥ 0, `scipy.optimize.least_squares`
  (trust region, finite-difference derivatives). With Gaussian noise of equal variance
  this is the maximum-likelihood estimate.
- **Starts.** For each seed, the couplings its PINN runs start from: the softplus draw
  (g2 near 1), and the same g1 with g2 = 0.05. The lower misfit is kept.
- **Uncertainty** (noisy data). 95% profile-likelihood interval of g2: the values whose
  χ², with g1 refitted, is within 3.84 of the minimum. Δχ²(JC) is the same quantity at
  g2 = 0. The sweep from |e,0⟩ is also repeated over 200 noise draws.

## Results: measurement noise, σ = 0.01, from |e,0⟩

Noise seed 0, the draw of the PINN sweep; all ten seeds give the same fit to within 0.005.
The last columns use 200 draws. "PINN" counts the seeds of `noise_sweep_basins.md` with
|g2 − 1| < 0.1.

Rabi data (true g2 = 1):

| g/ω | g2 of the fit (95% interval) | Δχ²(JC) | PINN | 200 draws: g2 (mean ± sd) | JC excluded at 95% |
|---|---|---|---|---|---|
| 0.01 | 0.00 (0–1.77) | 0.0 | 0/10 | 0.89 ± 0.77 | 2.5% |
| 0.05 | 1.04 (0.71–1.23) | 9.9 | 0/10 | 0.97 ± 0.17 | 77% |
| 0.067 | 1.02 (0.84–1.14) | 27 | 0/10 | 0.99 ± 0.08 | 100% |
| 0.1 | 1.01 (0.94–1.07) | 130 | 0/10 | 1.00 ± 0.04 | 100% |
| 0.14 | 1.004 (0.969–1.036) | 534 | 8/10 | 1.00 ± 0.02 | 100% |
| 0.2 | 1.002 (0.985–1.018) | 2.1e3 | 10/10 | 1.000 ± 0.009 | 100% |
| 0.5 | 1.000 (0.998–1.003) | 3.5e5 | 9/10 | 1.000 ± 0.001 | 100% |
| 1 | 1.000 (0.999–1.001) | 2.8e7 | 7/10 | 1.0000 ± 0.0005 | 100% |

For the two extra draws at g/ω = 0.1 and 0.067 the fit gives 0.999, 0.933 and 0.992, 0.843;
all four intervals exclude 0 and contain 1.

JC data (true g2 = 0): every interval contains 0. JC is excluded in 1.5–4% of the 200
draws, below the nominal 5% because g2 ≥ 0. The point estimate alone would mislead: for
noise seed 0 it is 0.24 at g/ω = 0.1 and 0.48 at 0.05, with intervals 0–0.48 and 0–0.93.

g1 = 0.9998–1.0001 on every noisy fit.

## Results: noiseless data

- **From |e,0⟩ (final sweep):** the truth on 160/160 seeds, to better than 0.003.
- **Coherent states and |g,0⟩, |e,0⟩, |g,1⟩:** 1340/1340 seeds, including those where the
  PINN discards a visible signal (all coherent states at g/ω = 0.05 and 0.067).
- **|e,1⟩ and Fock states with n ≥ 2:** 648/800. The other 152 fits stop in local minima
  at wrong couplings, sometimes far away (g2 up to 9.3). They are obvious: their mean
  absolute residual is at least 0.09, against at most 7e-7 for the correct fits.
- Pooling the seeds of a setting and keeping the lowest misfit gives the truth on 230/230
  settings, to better than 0.003.

Without noise the generating and the fitted model are the same, so recovering the
couplings only shows that the minimum is reached. The test of precision is the noisy
sweep.

## The start at g2 = 0.05

From |e,0⟩ with Rabi data the fit started at g2 = 0.05 reaches the truth on 80/80 seeds, at
every g/ω. The PINN started there is trapped on 80/80 (`final_sweep.md`). The data are
even in g2 for both methods. The difference is that here nothing opposes the weak pull of
the data near g2 = 0, whereas the PINN's ODE term favours the slower JC dynamics, and that
a least-squares step is scaled by the curvature. We did not separate the two effects.

## Cost

A fit takes 0.03 s (median; at most 0.4 s) on one M3 Pro core and 48 solutions of the
Schrödinger equation. All 254 settings and 3,200 noise-draw data sets took 1 min on 8
processes. The initial-state sweep of the PINN took 4,259 core-hours on the cluster.

## Conclusions

1. For this problem the direct fit is the better estimator. With σ = 0.01 it finds the
   full model down to g/ω = 0.067 on every draw, and at 0.05 on 77% of them, with
   intervals. The PINN returns JC on every seed at g/ω ≤ 0.1.
2. The JC result of the PINN between g/ω = 0.05 and 0.1 is therefore not forced by the data:
   it is a property of the method. Only at g/ω = 0.01 do these data leave g2 undetermined.
3. Where the data do not decide, the methods fail differently. The fit returns an arbitrary
   g2 with an interval that says so; the PINN returns g2 = 0 without one.
4. The fit needs several starts too: from |e,1⟩ and Fock states with n ≥ 2 a fifth of the
   seeds miss the truth. Unlike the PINN's failures, these cannot be mistaken for a
   simpler model that fits.

## Limits of the comparison

The fit is given the model class that generated the data, the exact initial state and the
noise level, on a system of dimension at most 80. The PINN is given the same except the
noise level, so the comparison is fair here, but it says nothing about large systems or
unknown dynamics. Noisy data exist only from |e,0⟩.

## Reproducing

```bash
uv run python scripts/direct_fit.py       # about 1 min; saved_artifacts/figures/direct_fit.json
```

Results from clean commit ae7dce1.
