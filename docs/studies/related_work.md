# Related work: PINNs that fit the data and return the wrong model

Novelty check of the paper, 2026-12-28. **Question:** has it been shown that a PINN
returns a false effective model because it cannot represent the fast dynamics?

Eight web searches: PINNs and Hamiltonian learning, the Rabi and JC models, spectral bias
in inverse problems, failures of model discovery. Abstracts were read for all papers
below; the full text was searched for the two marked *. This is not a systematic review:
no citation tracking, no Scopus or Web of Science.

## Already known, so not a contribution of the paper

- **A PINN can fit the field and return wrong parameters.** Several papers of 2026:
  [2608.15373](https://arxiv.org/abs/2608.15373) (separates the resolution of the data
  from the preference of the learned field and residual),
  [2608.16925](https://arxiv.org/abs/2608.16925) (tests for a wrong operator or an
  uninformative design), [2608.19187](https://arxiv.org/abs/2608.19187) (black-hole spin),
  [2606.18149](https://arxiv.org/abs/2606.18149) (friction coefficient with a bias of
  about 15% that does not depend on the noise),
  [2606.25151](https://arxiv.org/abs/2606.25151)* (a low loss does not validate the
  encoded parameter).
- **A conventional solver with an optimiser beats the PINN on inverse problems.**
  [2509.20191](https://arxiv.org/abs/2509.20191) (finite elements, viscosity) and
  [2606.03210](https://arxiv.org/abs/2606.03210)* (differentiable finite elements,
  pavement layers).
- **Spectral bias of PINNs and its remedies.** Cited in the draft;
  [2602.19265](https://arxiv.org/abs/2602.19265) is a recent analysis with guidelines.
- **PINNs that learn Hamiltonians.** Cited in the draft, including
  [2506.10379](https://arxiv.org/abs/2506.10379).

## The closest paper

[2606.03210](https://arxiv.org/abs/2606.03210)*: in a PINN with domain decomposition one
elastic modulus collapses towards zero while the data are fitted well. The authors
attribute it to the physics being a soft constraint, and expect spectral bias to rule out
the plain PINN. They do not vary the input scale. The result is an unphysical value, not a
valid simpler model.

## Not found

- A PINN whose spectral bias turns the full model into its averaged (rotating-wave) model.
- A control with data simulated from the simpler model, used to tell a justified
  simplification from a false one.
- PINNs applied to the Rabi–JC reduction, apart from the dissertation this work comes from
  (UFSCar, 2026), which the paper should cite.

## Consequences for the paper

1. The contribution is the mechanism and the control: a fast term is switched off, and
   what is left is a model that physicists accept. "PINNs can return wrong parameters" and
   "a direct fit is better" support it but are not new.
2. The mechanism therefore needs a causal test (`input_scale_protocol.md`).
3. Cite at least 2608.15373, 2606.03210 and 2509.20191.
