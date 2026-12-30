# Does a larger input scale remove the false Jaynes–Cummings models?

**Question:** in the initial-state sweep the PINN returns the JC model (g2 = 0) from Rabi
data that contradict it, most clearly from coherent states at g/ω = 0.05 and 0.067. Is
spectral bias the cause, and does a larger `model.input_scale` s remove it? Is training for
longer enough?

**Answer:** spectral bias is **one cause among several** (the verdict of the criteria fixed
before the runs). At ω = 15 a larger s removes the false models from both coherent states.
At ω = 20 no setting passes: with 150k epochs a larger s turns g2 = 0 into g2 = 0.84–0.94
in three of four cases, too low and not converged. Longer training alone changes nothing.

The supervised test, the predictions and the criteria are in
[input_scale_protocol.md](input_scale_protocol.md), written before the runs. This report
gives the outcome.

## Runs

| part | configs | settings | s | epochs | runs | commit |
|---|---|---|---|---|---|---|
| 2 | `configs/input_scale/` | \|g, α = 0.5⟩, \|g, α = 1⟩ at ω = 15, 20; \|e,0⟩ at ω = 10, 15 | 20, 40 | 150k; 50k at ω = 20 | 960 | 8057fce |
| 2, reference | `configs/initial_states/` | the same | 10 | the same | – | 82f7877 |
| 3 | `configs/input_scale_long/` | the two coherent states at ω = 20 | 10, 20, 40 | 150k | 480 | 27bc06f |

Rabi and JC data without noise, seeds 110–119, four candidates per seed (g2 started near 1
or at 0.05, ODE weight 1 or 5), lowest unweighted total loss. Part 3 was added after the
results of Part 2 and is reported apart from them. All runs finished; all come from clean
trees. The runs at s = 10 of Part 2 were made at another commit of the same code on the
same cluster.

A setting **passes** if at least 8/10 seeds have |g2 − 1| < 0.05 and its median data loss
is at most 1.5 times that of its JC control at the same s; the control needs g2 < 0.05 on
at least 9/10 seeds.

## Results

Rabi data, selected runs. "Full" and "JC" count seeds with |g2 − 1| < 0.05 and g2 < 0.05;
losses and fidelity are medians; Δ is the data loss of a perfect JC solution.

### Part 2

| state, ω | epochs | s | full | JC | g2 | data loss | / control | / Δ | ODE loss | fidelity | control, max g2 | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| \|g, α = 0.5⟩, 15 | 150k | 10 | 0 | 10 | 0.000 | 4.0e-3 | 13.2 | 0.95 | 0.8e-3 | 0.9976 | 0.000 | fail |
| | | 20 | 9 | 0 | 0.944–0.957 | 0.4e-3 | 1.23 | 0.09 | 2.2e-3 | 1.0000 | 0.000 | **pass** |
| | | 40 | 10 | 0 | 0.951–0.962 | 0.4e-3 | 1.00 | 0.10 | 2.2e-3 | 1.0000 | 0.002 | **pass** |
| \|g, α = 1⟩, 15 | 150k | 10 | 0 | 7 | 0.000–0.909 | 8.0e-3 | 7.9 | 1.00 | 1.1e-3 | 0.9969 | 0.000 | fail |
| | | 20 | 10 | 0 | 0.955–0.966 | 1.2e-3 | 1.17 | 0.15 | 2.4e-3 | 1.0000 | 0.000 | **pass** |
| | | 40 | 10 | 0 | 0.962–0.972 | 1.1e-3 | 1.10 | 0.14 | 2.7e-3 | 1.0000 | 0.001 | **pass** |
| \|g, α = 0.5⟩, 20 | 50k | 10 | 0 | 10 | 0.000 | 2.9e-3 | 6.8 | 0.97 | 1.1e-3 | 0.9987 | 0.000 | fail |
| | | 20 | 0 | 10 | 0.000 | 2.9e-3 | 5.5 | 0.97 | 1.5e-3 | 0.9987 | 0.000 | fail |
| | | 40 | 0 | 6 | 0.001–0.294 | 3.0e-3 | 4.1 | 0.98 | 2.2e-3 | 0.9987 | 0.054 (9/10) | fail |
| \|g, α = 1⟩, 20 | 50k | 10 | 0 | 10 | 0.000 | 6.1e-3 | 3.6 | 1.03 | 1.6e-3 | 0.9983 | 0.000 | fail |
| | | 20 | 0 | 0 | 0.287–0.744 | 3.3e-3 | 1.89 | 0.56 | 3.4e-3 | 0.9997 | 0.000 | fail |
| | | 40 | 0 | 0 | 0.715–0.844 | 2.7e-3 | 1.38 | 0.45 | 4.9e-3 | 0.9998 | 0.001 | fail |
| \|e,0⟩, 10 | 150k | 10 | 0 | 10 | 0.000 | 2.5e-3 | 2.8 | 0.69 | 1.0e-3 | 0.9965 | 0.000 | fail |
| | | 20 | 3 | 5 | 0.000–0.970 | 1.7e-3 | 2.3 | 0.46 | 1.5e-3 | 0.9982 | 0.004 | fail |
| | | 40 | 5 | 0 | 0.937–0.962 | 0.8e-3 | 1.18 | 0.22 | 2.2e-3 | 1.0000 | 0.017 | fail |
| \|e,0⟩, 15 | 150k | 10 | 0 | 10 | 0.000 | 1.4e-3 | 1.48 | 0.90 | 1.1e-3 | 0.9985 | 0.000 | fail |
| | | 20 | 0 | 10 | 0.000 | 1.3e-3 | 1.75 | 0.81 | 1.3e-3 | 0.9985 | 0.000 | fail |
| | | 40 | 0 | 6 | 0.000–0.300 | 1.2e-3 | 1.73 | 0.74 | 1.6e-3 | 0.9985 | **0.090 (7/10)** | fail |

2 of 4 coherent settings pass at s = 20: **one cause among several**.

### Part 3: 150k epochs at ω = 20

| state | s | full | JC | g2 | data loss | / control | / Δ | ODE loss | fidelity | control, max g2 | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| \|g, α = 0.5⟩ | 10 | 0 | 10 | 0.000 | 2.9e-3 | 10.0 | 0.97 | 0.8e-3 | 0.9987 | 0.000 | fail |
| | 20 | 0 | 9 | 0.000–0.118 | 2.9e-3 | 9.0 | 0.97 | 1.0e-3 | 0.9987 | 0.000 | fail |
| | 40 | 0 | 0 | 0.836–0.892 | 0.5e-3 | 1.37 | 0.18 | 2.7e-3 | 1.0000 | 0.002 | fail |
| \|g, α = 1⟩ | 10 | 0 | 10 | 0.000 | 6.0e-3 | 5.9 | 1.01 | 1.1e-3 | 0.9983 | 0.000 | fail |
| | 20 | 0 | 0 | 0.906–0.923 | 1.4e-3 | 1.40 | 0.23 | 2.8e-3 | 1.0000 | 0.000 | fail |
| | 40 | 0 | 0 | 0.908–0.938 | 1.2e-3 | 1.19 | 0.20 | 3.3e-3 | 1.0000 | 0.000 | fail |

No setting passes at any s, so for both states the conclusion fixed in advance is
**another cause remains at ω = 20**. The three settings with g2 = 0.84–0.94 meet the
condition on the data loss and fail the one on g2.

**Not converged.** In those three, g2 still changes over the last 10% of the training: by
+0.012, +0.005 and +0.007 in the median, upwards on 10/10, 8/10 and 10/10 seeds. Whether it would reach 1
is unknown. The stopping rule excludes longer runs.

g1 = 0.998–1.000 on every selected run of both parts, Rabi and JC data.

## Predictions

| prediction | outcome |
|---|---|
| Part 2: coherent states pass at s = 20 | half right: at ω = 15, not at 20 |
| Part 2: and at s = 40 | the same |
| Part 2: \|e,0⟩ at ω = 10 stays JC | **wrong**: 3/10 full at s = 20; at s = 40 g2 = 0.937–0.962 on all seeds |
| Part 2: \|e,0⟩ at ω = 15 open | stays JC at s = 20; g2 ≤ 0.30 at s = 40 |
| Part 2: g2 < 0.05 on all JC data | **wrong at s = 40**: up to 0.054 (1 seed) and 0.090 (3 seeds) |
| Part 3: \|g, α = 1⟩ fails at s = 10, passes at 20 and 40 | **wrong at 20 and 40** (0.906–0.938) |
| Part 3: \|g, α = 0.5⟩ fails at s = 10 and 20; 40 open | right; at 40 it fails with g2 = 0.836–0.892 |

## What the runs say

- **The input scale decides whether the false model appears**, in three of the four coherent settings
  at s = 20 (150k epochs) and in all four at s = 40. Everything else is equal, so the false
  models at s = 10 come from the network and not from the data.
- **Length alone does nothing.** At s = 10 and ω = 20, tripling the training leaves g2 = 0 on 20/20 seeds,
  although the supervised fit with s = 10 learns the fast dynamics within 50k epochs.
  Together with a larger s, length matters: for |g, α = 1⟩ g2 goes from 0.29–0.74 to
  0.91–0.92 at s = 20.
- **Representation is not sufficient.** At ω = 20 the supervised error is smallest at
  s = 20, yet |g, α = 0.5⟩ gives JC there and not at s = 40. The rule "take the s with the
  best supervised fit" fails for this setting.
- **The learned g2 is biased low** even where it passes: 0.944–0.972 at ω = 15 from
  noiseless data, against 1 to better than 0.003 for the direct fit
  (branch `experiments/direct-fit`).
- **The start matters.** Of the starts at g2 = 0.05, all reach the full model for |g, α = 1⟩
  at ω = 15 (s = 20, 40), for |g, α = 0.5⟩ at ω = 15 (s = 40) and, with 150k epochs, come to 0.92–0.94 for
  |g, α = 1⟩ at ω = 20 (s = 40), all with ODE weight 1. For |g, α = 0.5⟩ at ω = 20 (s = 40) and
  |g, α = 1⟩ at ω = 20 (s = 20), only the start near 1, close to the true value, works.
- **A larger s has a price.** At s = 40 one control fails: |e,0⟩ at ω = 15 gives
  g2 up to 0.090 from JC data.
- **The data loss against the control stays a good alarm.** Every coherent
  setting where most seeds give JC has a median ratio of 3.6 or more; those with g2 > 0.8 on
  every seed have at most 1.4. It does not measure the accuracy of g2: 0.84 also passes.

### Seen afterwards, not tested

- Three selections, all for |g, α = 0.5⟩ at ω = 20, s = 40 and 50k epochs, discarded a
  candidate with g2 > 0.5 for one with g2 < 0.05. No candidate within 0.05 of 1 was ever
  discarded for a JC one.
- **The total loss does not choose s.** For |g, α = 0.5⟩ at ω = 20 (150k epochs) the median
  total loss is 5.0e-3 at s = 10 with g2 = 0 and 5.1e-3 at s = 40 with g2 = 0.84–0.89. The
  data loss does: 2.9e-3 against 0.5e-3.

## Limits

- s changes the frequencies of the first layer and also the conditioning of the training.
  The runs show that the network's treatment of fast dynamics is the cause at ω = 15, not
  through which of the two it acts.
- Two coherent states with the atom in |g⟩ and |e,0⟩; no noise; no Fourier features or
  other architectures.
- Input scaling as a remedy for a wrong parameter is known (Ko and Park 2025, Yin et al. 2026).
  Here it serves as a test of the cause.

## Reproducing

```bash
scripts/cluster.sh up && scripts/cluster.sh submit configs/input_scale    # Part 2
scripts/cluster.sh submit configs/input_scale_long                        # Part 3
uv run python scripts/input_scale_results.py --workers 8                  # the tables, 10 s
```

The s = 10 runs of Part 2 are those of `configs/initial_states/`.
