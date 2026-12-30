# Study reports

Each report states its question, configs, results, conclusions and how to reproduce
them. In the order they build on each other:

| Report | Question | Main result |
|---|---|---|
| [coherent_squeeze.md](coherent_squeeze.md) | Why do `atom_coherent` and `atom_squeeze` fail to recover g1? | Excitation truncation, ODE mean reduction and lr 1e-3 fix the coherent state; the squeezed state stays at g1 ≈ 0.65 |
| [legacy_reproduction.md](legacy_reproduction.md) | Do the legacy results reproduce, and does the Rabi-loss claim hold where the counter-rotating terms are visible? | g1 and the state are recovered when training converges (seed-dependent with the legacy settings); at ω = 5 the PINN sets g2 ≈ 0 whatever its true value |
| [g2_bias.md](g2_bias.md) | Why does the PINN switch off a visible g2? | Spectral bias: the network cannot represent the counter-rotating dynamics; input 10t (`model.input_scale`) fixes it |
| [positivity_benchmark.md](positivity_benchmark.md) | abs or softplus for the couplings? | abs with the softplus start (`physics.coupling_draw`) is as accurate and 4–10× faster at removing an unsupported g2 |
| [rwa_sweep.md](rwa_sweep.md) | Does the PINN learn the effective JC model where the RWA holds and the full model where it does not? | Yes at both ends; the switch lies between g/ω = 0.067 and 0.1 and reflects a parsimony bias of the method |
| [g2_start.md](g2_start.md) | What if g2 starts near 0? | A trap at every ω, from a symmetry (the data are even in g2); protocol: two starts, lowest total loss |
| [measurement_noise.md](measurement_noise.md) | Does the result survive noisy data (σ = 0.01, about 2500 shots)? | Yes: effective model where the RWA holds, full model where it does not, two-start selection still right; the PINN filters the noise |
| [final_sweep.md](final_sweep.md) | The paper's result: the sweep with 10 seeds and two g2 starts | JC model on every seed for g/ω ≤ 0.067, full model on every seed at g/ω = 0.2, 0.5 and on 7/10 at g = ω; at the switch, 3/10 (g/ω = 0.1) and 8/10 (0.14) full; JC-data control passed 80/80 |
| [noise_sweep_basins.md](noise_sweep_basins.md) | Does the final sweep hold with noise (σ = 0.01), and where does the full model's basin start at the switch? | Both ends hold (JC for g/ω ≤ 0.067, full model at 0.2, 0.5; control 120/120), but noise moves the switch: ω = 10 gives JC on 30/30 although the data still resolve g2. Without noise the full model's basin at ω = 10 starts at g2 ≈ 0.75–1; at ω = 15 no start up to 1.5 reaches it |
| [direct_fit.md](direct_fit.md) | What does a least-squares fit of (g1, g2), without a network, give on the same data? | The full model down to g/ω = 0.067 with noise (77% of draws at 0.05), where the PINN returns JC up to 0.1; only at 0.01 is g2 undetermined |
| [initial_states_protocol.md](initial_states_protocol.md) | Does the sweep's picture hold for other initial states (Fock, coherent)? | Protocol fixed before the runs (growing window; four candidates per seed: two g2 starts × ODE weight 1, 5); α up to 2 on [0, 2π] passes its hardest points on two pilot seeds; results pending |
| [input_scale_protocol.md](input_scale_protocol.md) | Can the network represent the dynamics at each input scale, and how will the PINN runs be judged? | A network with input 10t learns the fast dynamics at ω = 15 and 20 later and less accurately than with 20t; predictions and criteria fixed before the runs |
| [input_scale.md](input_scale.md) | Is spectral bias the cause of the false JC models, and does a larger input scale remove it? | One cause among several: input 20t or 40t removes them from coherent states at ω = 15; at ω = 20, even with 150k epochs, g2 reaches at most 0.84–0.94; longer training alone changes nothing |
| [loss_weights_protocol.md](loss_weights_protocol.md) | Does a smaller ODE weight or a decaying learning rate bring g2 to the truth at input 40t, and does the weight alone remove the false JC models at 10t? | Frozen protocol, no runs yet: 64 configs, criteria fixed before the runs, confirmation on new seeds |
| [related_work.md](related_work.md) | Is the finding of the paper new? | Wrong parameters behind a good fit are known; a false rotating-wave model caused by spectral bias was not found |

## Conventions shared by the reports

- Per-seed numbers (final couplings; losses as the mean of the last 1k epochs;
  fidelity and ⟨O⟩ MAE against the exact solution on the training grid) come from
  `scripts/summarize_runs.py saved_artifacts/runs/<experiment>`.
- Every quoted run comes from a clean commit, recorded in its `meta.json` and in the
  output directory's name.
- "Fit floor": the data loss (MAE of ⟨a†a⟩, ⟨σ+σ-⟩) a successful run reaches, about
  1–2e-3 after 50k epochs. A difference in the data below it is not resolved.
- Total losses are compared only between runs with the same training settings, apart
  from the start and the loss weights (the total is unweighted).
