# HVMF motion engine: architecture and mathematics

HVMF generates stochastic horizontal HMD translation from recent executed motion and coarse spatial/temporal requests. Human motion realism remains the research objective. Reaching an endpoint, following a speed band, rendering a convincing demonstration and predicting cybersickness are distinct claims; none implies the others.

This document describes the inspected frozen implementation. **VERIFIED** means supported by its source and existing engineering evidence, **THEORY** means a mathematical identity under its stated assumptions, and **HYPOTHESIS** means an adaptation whose broader human validity is unestablished. Bibliographic evidence and alternatives appear in [SOURCES.md](SOURCES.md). Historical study outcomes are documented separately.

The collaboration export was also run locally: the fixed synthetic 12-second plan retained all eight members and matched the original frozen engine's raw output exactly; the separate 84-tick event call completed with all eight members. Access to the private research workspace was denied during both packaged calls. These are packaging/interface checks in the tested Windows/CUDA environment, not new model acceptance. The event sample had no failures and therefore did not newly test expiry release. Evidence: [packaging verification](evidence/packaging_verification.json).

## Runtime responsibilities

```mermaid
flowchart TD
    A[Scene and intent planner: external / future] --> B[Validated coarse request and original deadline]
    H[Executed 20-increment history] --> C[Learned organizer and speed/spatial subgoal heads]
    B --> C
    H --> D[GRU encoding + learned joint six-step mixture]
    C --> D
    B --> E[Remaining-horizon AR2 extension + Gaussian goal factors]
    D --> E
    E --> F[Prefix-conditioned learned feedback at each tick]
    F --> G[Declared stochastic speed/path/position sampling law]
    G --> I[Six actual increments; append to persistent state]
    I --> H
    I --> J[Unity / viewer and future exposure evaluator]
    K[Separate BaseHeading and ExtraHead presentation] --> J
```

The planner supplies coarse requests; it does not supply a future frame-by-frame answer. The organizer chooses a supported discrete goal/trend class and local continuous targets from current state. The low-level executor samples native 10 Hz increments. A lifecycle layer retains history, position, random streams and deadlines across requests. Rendering and any eventual risk evaluator consume the generated motion without redefining its scientific metrics.

Stage names denote research lineage, not a sequence of independent neural networks applied to every frame. Several historical adapters are loaded for compatibility and alternate paths; the selected ordinary path primarily uses the GRU/I2 encoding, T2-J1 organizer/speed head, T2-S1 spatial head, MCL3-L joint prior, MCL4 feedback head and MCL5 scalar calibration, followed by MCL7/MCL8 execution logic. Do not describe every loaded adapter as an active additional correction.

## Learned motion distribution

**VERIFIED.** Let `d_t=(dx_t,dz_t)` be a displacement over `dt=0.1 s` in source length units `L`. The inherited source normalization is `s=0.04152921097194805 L`. The history is the last 20 increments, not 20 absolute positions. The GRU processes `d/s`, has one recurrent layer of width 32, and starts with zero hidden state each encoding call. Persistent state means a persistent rolling history; it does not mean carrying a hidden GRU tensor indefinitely.

The original GRU-MDN predicts three bivariate Gaussian components for one increment. Its head emits a logit, two means, two positive scales and one correlation per component. Scales use `0.01+softplus`, correlation uses `0.995*tanh`. This models a multimodal next-step density, following the MDN principle [Bishop 1994](https://research.aston.ac.uk/en/publications/mixture-density-networks/). The GRU's role is history encoding, not a claim that the language-domain evidence of [Cho et al. 2014](https://aclanthology.org/D14-1179/) establishes HMD realism.

MCL2 replaces independent one-step packet construction with a joint distribution over six normalized increments:

\[
y=(d_{t+1,x},d_{t+1,z},\ldots,d_{t+6,x},d_{t+6,z})/s\in\mathbb R^{12},\qquad
p(y\mid f)=\sum_{k=1}^{3}\pi_k(f)\,\mathcal N(y;\mu_k(f),L_k(f)L_k(f)^T).
\]

Its 100 inputs are 56 encoded history/condition features, 40 flattened normalized history coordinates, and a four-way condition-mode indicator. The selected `JointGMM` is an MLP `100 -> 128 tanh -> 128 tanh -> 273`, or `3*(1+12+78)`. A positive-diagonal lower-triangular factor represents the full 12-dimensional covariance. Off-diagonal entries express both cross-axis and cross-time dependence, so the model can learn correlations between successive increments rather than relying only on repeated one-step samples.

The selected current executor does **not** merely choose one component and emit an untouched six-step Gaussian sample: later conditioning, adaptive feedback and the finite-volume sampler define its executed law.

### Selective control knowledge transfer

**VERIFIED implementation; project-specific adaptation.** MCL3-L retains a frozen `FULL_FIT` joint prior and adds a `100 -> 64 tanh -> 75` FLEX residual. Per component it changes one logit, 12 means and 12 positive row scales:

\[
\pi' = \operatorname{softmax}(\log\pi+\Delta\ell),\quad
\mu'_k=\mu_k+\Delta\mu_k,\quad
L'_k=D_k L_k,\quad D_{k,ii}=\exp(1.5\tanh r_{k,i}).
\]

Positive row scaling preserves each component's correlation matrix while changing marginal scales. Historical training transferred selected goal-response differences of endpoint and terminal-speed functions from a frozen teacher, with real-motion likelihood and task-risk considerations. The response estimator uses independent Monte Carlo groups A/B in a product `(delta_A-delta_teacher)*(delta_B-delta_teacher)`; it is not ordinary squared error on a single noisy estimate. Teacher trajectories remain model evidence, not new human labels. This is related to knowledge transfer, but it is **not** the temperature-softmax classification loss of [Hinton et al. 2015](https://arxiv.org/abs/1503.02531). No transfer learning runs during inference.

## Mathematical request conditioning

### True remaining horizon and AR2 suffix

**VERIFIED.** At a six-tick boundary, `H=original_deadline-global_tick` is one of `6,12,18,24`. The learned packet covers only six ticks. For a longer remaining horizon, MCL7 extends it with the frozen two-lag model

\[
d_j=\beta_1 d_{j-1}+\beta_2 d_{j-2}+\epsilon_j,\qquad \epsilon_j\sim\mathcal N(0,\sigma^2 I_2).
\]

The suffix is a linear transformation of the first six increments and independent innovations. Consequently it retains the learned first-six marginal and propagates its correlations into the suffix. Only the first six conditioned increments are executed; the next boundary rebuilds the distribution from actual motion and the shorter remaining time. The selected `HORIZON_VALID_UNPOOLED` uses pool weight zero: it does not additionally multiply the learned six-step marginal by an AR prior. The AR2 suffix is an estimated extrapolation model, not a learned 24-step neural forecast or a proof of indefinite stability.

### Gaussian factors

**THEORY.** For component `y~N(mu,Sigma)` and a finite-noise linear factor
`exp[-(Ay-b)^T R^-1(Ay-b)/2]`, with positive diagonal `R`, define `S=A Sigma A^T+R`. Then

\[
\mu^+=\mu+\Sigma A^T S^{-1}(b-A\mu),\qquad
\Sigma^+=\Sigma-\Sigma A^T S^{-1}A\Sigma.
\]

The mixture weights must also change:

\[
\pi_k^+\propto\pi_k Z_k,\quad
Z_k=|I+R_k^{-1/2}A_k\Sigma_k A_k^TR_k^{-1/2}|^{-1/2}
\exp[-\tfrac12(b_k-A_k\mu_k)^TS_k^{-1}(b_k-A_k\mu_k)].
\]

This is the normalization of the implemented *unnormalized potential*. If rows/operators differ by component, it is a factor on the joint component/trajectory variable; do not claim it is necessarily one common trajectory-only observation likelihood. `bridge.gaussian_potential` implements the update with Cholesky solves in float64 and no covariance jitter or output repair. Gaussian conditioning is established algebra; [Rasmussen and Williams, Chapter 2](https://gaussianprocess.org/gpml/chapters/RW2.pdf) and the trajectory-conditioning precedent [Paraschos et al. 2013](https://proceedings.neurips.cc/paper_files/paper/2013/hash/e53a0a2978c28872a4505bdb51db06dc-Abstract.html) motivate tractable uncertain targets, but neither validates this HMD model.

**VERIFIED approximation.** Position rows sum all remaining X/Z increments toward the current target minus actual position. Speed factors linearize the three terminal chord norms around component means. Two fixed linearization passes are used; each conditions the original extended prior, avoiding repeated multiplication of the same factor. A zero-direction chord disables that projected speed row. The final six-step marginal is passed to the executor. This is a finite-noise Gaussian planning surrogate, not exact conditioning on nonlinear speed norms and not an exact bridge of the subsequent adaptive process.

## Learned feedback and the executed probability law

For a fixed packet, `MCL4.model.conditional` computes the exact next-two-coordinate conditional given the already executed prefix. In Cholesky form, if `z_p=L_pp^-1(y_p-mu_p)`, its component mean is `mu_t+L_tp z_p`, its Cholesky factor is the corresponding 2-by-2 diagonal block, and its component weight includes the prefix likelihood.

**VERIFIED.** A separately learned DENSE feedback head receives the refreshed 100 features at every native tick. It changes the conditional law in whitened coordinates:

\[
\mu'_k=\mu_k+L_k\delta_k,\qquad
L'_k=L_k\begin{bmatrix}e^{1.5\tanh a_k}&0\\b_k&e^{1.5\tanh c_k}\end{bmatrix},
\quad\alpha'=\operatorname{softmax}(\log\alpha+\Delta\ell).
\]

The shear and mean residual are unbounded; diagonal bounds are not bounds on every covariance eigenvalue. With a zero head the chain rule recovers the reference packet distribution. With learned feedback, the process is the product of adaptive conditionals; prefix responsibilities are no longer a persistent latent-component posterior for that changed process. Feedback consumes real executed increments, not teacher-forced future positions.

### Terminal chord, path and position constraints

For the most recent three increments,

\[
c_t=\|d_{t-2}+d_{t-1}+d_t\|/0.3,\qquad
p_t=(\|d_{t-2}\|+\|d_{t-1}\|+\|d_t\|)/0.3.
\]

Chord speed can be small while path speed is large when motion reverses. At the final three ticks of the final block, the active sampler combines the chord annulus, a disk enforcing the human-reference path allowance, and at the last tick an endpoint disk. The path allowance is `speedHigh + gap_window_q95[bin]`, where `bin=searchsorted(chord_tertile_edges,(low+high)/2,side='right')` in the fold0 outer-training reference. It is not an instantaneous-speed cap.

**VERIFIED numerical law, not exact truncated Gaussian.** `polar_domain.py` constructs a normalized continuous finite-volume approximation `q_D` over the annulus/disk intersection and samples

\[
p_{exec}(d)=0.01p_{GMM}(d)+0.99q_D(d).
\]

The 1% full-support branch deliberately permits constraint violations. A geometrically empty or numerically unresolved positive-area domain falls back to the original whole-row GMM using the original random tape; these causes are separately flagged. There is no rejection-until-success, best-member selection, output projection or annulus-only relaxation. Numerical normalization and correct density scoring do not make constraints certain or establish human realism. Native acceleration and jerk can remain high, and retained failures must remain visible.

## What MCL8 changes

**VERIFIED interface distinction.** Ordinary `HvmfSession` calls use `MotionState.context()` without `m8_context`. `MCL8 CONTINUOUS_HORIZON` then delegates to MCL7 `HORIZON_VALID_UNPOOLED`; the MCL8 name does not mean newly trained weights or a different ordinary-plan sampling law.

The separate historical event interface supplies the actual event stage, original deadline and failure flag through `event_context`. `CONTINUOUS_HORIZON` releases an expired spatial constraint while preserving its failure record, uses a six-tick continuing context, and retains motion/history/randomness. It prevents indefinitely chasing a failed expired spatial request. It does not retrospectively declare success, restart a trajectory, move the deadline or repair motion after sampling. The optional `STATE_BRIDGE` candidate adds a finite-noise second-difference preference using the executed boundary history; it is a separate, non-default research mechanism.

Ordinary streaming instead stops advancing at the deadline until the caller consumes `SUCCESS`/`FAILED` and submits the next request. It always reports `constraintReleased=False`. The two lifecycle policies must not be conflated.

## Coordinates, presentation and remaining validity limits

The runtime uses world XZ increments. Translating the initial world position and all absolute waypoints consistently does not rotate or reshape motion. Arbitrarily rotating history, requests or generated output is not established as equivariance of the learned model. `+Z forward / +X right` is a declared planning/view convention, not an anatomical body-forward or gaze coordinate system. Source documentation provides nominal-metre evidence, while records and metrics retain `L` to avoid claiming per-record calibration.

Camera presentation separates `BaseHeading` from `ExtraHead`: the former is a fixed-world or movement-following yaw policy; the latter is a separate head-orientation contribution. Neither changes native translation. An independent head signal or display yaw is not a jointly learned translation/rotation response, and movement-following gaze is not evidence of intention. Future active observation needs explicit scene targets and a separately validated gaze/head contract.

The current engine does not consume scene meshes, obstacle maps, visual saliency or cybersickness labels. There is no established collision guarantee, universal human instruction-response model, six-degree-of-freedom joint human model or validated cybersickness predictor. Longer execution and successful engine packaging demonstrate bounded engineering behavior, not universal acceptance of the motion distribution.

## Source navigation

Repository layout proposed for collaboration: wrapper under `scripts/hvmf_motion_engine/`; frozen relative-layout assets under `models/hvmf/`; examples under `demo/hvmf/`.

| Concern | Source below `models/hvmf/scripts/` |
| --- | --- |
| Original one-step GRU-MDN | `hvmf_gru_mdn/model.py` |
| Joint temporal packet | `hvmf_mcl2/sequence_model.py` |
| Selective residual prior | `hvmf_mcl3l/model.py`, `execute.py` |
| Conditional law and feedback | `hvmf_mcl4/model.py`, `engine.py` |
| Calibrator and Gaussian factors | `hvmf_mcl5/bridge.py`, `execute_candidate.py` |
| AR2 horizon and constraints | `hvmf_mcl7/declared_probability.py`, `runner.py`, `polar_domain.py`, `human_reference.py` |
| Persistent stream and event lifecycle | `hvmf_mcl8/stream_block.py`, `transition_state.py`, `runner.py` |
| Optional second-difference preference | `hvmf_mcl8/transition_probability.py` |

The public wrapper remains `hvmf_engine.py`; its `HvmfSession` API and failure semantics are specified in [INTEGRATION_GUIDE.md](INTEGRATION_GUIDE.md).
