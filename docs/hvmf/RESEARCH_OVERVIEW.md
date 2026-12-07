# HVMF research overview: learned motion, goal execution, and current evidence

**Evidence cut-off: 6 December 2026. Research handoff; not a model-promotion statement.**

HVMF (Human View Motion Foundation / Human View Motion Generator) studies how to generate human-like HMD viewpoint motion with natural variability, temporal continuity, goal responsiveness, and sustained execution. Its intended downstream use is VR scenario simulation and eventual cybersickness risk pre-assessment. The current transferable implementation is a **stochastic horizontal translation engine plus a verified Unity demonstration**, not an accepted model of complete human behaviour or a validated predictor of discomfort.

The project has established useful learned prediction and control capabilities. It has also repeatedly found that better target completion, smoother derivatives, and better human-motion likelihood are different objectives. The current MCL8 execution candidate preserves major MCL7 task-control gains and reduces abnormal jerk during a difficult return sequence, but it still fails formal acceptance conditions. The final 60-second demonstration verifies generation and execution of a predefined engineering plan; it does not overturn those research conclusions.

This document is self-contained about the main findings. [The evidence ledger](evidence_ledger.json) contains exact saved aggregate values, intervals, cohorts, original JSON pointers, and source hashes. [Source bindings](source_sha256_bindings.json) identify the immutable research archive without exposing personal filesystem paths. These are archive locators, not a claim that every private research file is included in the portable package. The detailed engine mathematics, dependency graph, API, and run instructions are separate handoff documents.

## 1. Research problem and evidence boundaries

The intended architecture has three functional levels: scene/behaviour intent; mid-level organization of spatial and temporal subgoals; and low-level stochastic continuous motion execution. Historical labels such as CE1 or MCL4 identify experiments and reusable assets, not independent components that should all be loaded as one runtime stack.

The translation research uses 10 Hz X/Z increments and, in the established interface, the previous 20 increments (2 seconds) as history. A local block normally contains six increments (0.6 seconds); the original macro task lasts 24 ticks (2.4 seconds). Later studies add event sequences and longer repeated requests. Current head rotation is a separate legacy simulated stream. Display heading and optional extra head motion do not constitute a jointly learned translation–rotation model or live HMD tracking.

The principal development source is the project's admitted **Fit22** subset of CREATTIVE3D real-walking/normal-vision data. “22” denotes the admitted participants, not the size of the full published dataset. The original dataset covers contextual road-crossing VR behaviour under multiple walking and vision conditions; it was not collected as a response dataset for HVMF's later spatial/velocity commands. See Wu et al., *Scientific Data* 12, 330 (2025), [DOI](https://doi.org/10.1038/s41597-025-04560-5), [PubMed record](https://pubmed.ncbi.nlm.nih.gov/40000685/).

Three distinctions govern all conclusions here:

- **Retrospective coarse goals versus actual instructed responses.** Many early target labels are derived from observed future motion. They can test conditional synthesis when such goals are supplied at deployment. They do not establish how a person responds to a new instruction. Later externally constructed goals remove that target-construction dependency, but still have no matching human response trajectory.
- **Participant inference versus repeated samples.** Cross-validation separates participants within each experiment, but this development cohort has been examined repeatedly across experiments. Windows, relabelled views, random seeds, and stochastic members are not new independent participants. Reported participant bootstrap intervals are development evidence, not an untouched confirmatory study or simultaneous confidence guarantees across all experiments.
- **Engineering control versus human authenticity.** A target reached, a reduced jerk tail, an exact replay, and a passing renderer test establish different properties. No study in this handoff establishes cybersickness validity, perceived naturalness, or physiological comfort.

Historical quantitative results retain source units **L**, L/s, L/s², and L/s³. Later source metadata supports a nominal metre declaration with scale one, which informed the Unity mapping; individual recording calibration is not established, and historical unit-admission conclusions were not retrospectively rewritten. Neither low speed nor a small chord speed alone proves a human intention to stop.

## 2. From learned motion to continuous goal execution

### Stage 1: learned probability improves over a traditional baseline, with residual motion failures

The V1.3 study extended the existing small GRU mixture-density model's training budget under the same evaluation protocol. The model represents a conditional distribution over the next 2D increment; its autoregressive generated history supplies temporal context. This was already temporal learning, although it did not directly model the full covariance of a future six-step block.

On the same held-out Stage 1 evaluation, a learned GRU-MDN improved likelihood and joint energy score over World-AR2, a linear autoregressive statistical baseline:

| Model | Source-unit NLL (lower) | Joint energy score (lower) |
|---|---:|---:|
| World-AR2 (linear statistical baseline) | -6.35476 | 0.008351 |
| GRU-MDN V1.2 | -7.45205 | 0.006213 |
| GRU-MDN V1.3 | -7.60711 | 0.005928 |

The V1.3 minus V1.2 source-unit NLL difference was −0.15506, with a participant 95% interval [−0.20536, −0.11131], n=22. Negative continuous-density NLL values are valid; these scores must not be compared numerically with later 12D block NLLs. Early LOW survival at 0.6 seconds improved to 11.3814%, yet remained far below the matched human 33.6905%. Direction/turning deterioration and longer-rollout drift remained. The recorded outcome was additional partial motion gain with an optimization–motion tradeoff, **not Foundation promotion**. [Ledger: `S1.*`]

Behaviour factorization, goal/trend organization, and the T1/GO1 sequence of studies supplied the route to continuous goal conditioning. These older experiments are lineage and reusable evidence; their version numbers do not imply that every candidate was accepted. CE1 is the common parent for the subsequent independent temporal and spatial investigations.

### CE1 and CE2-T: learn local requests and inherit the true terminal task

CE1 learned continuous local speed subgoals and an execution adapter. Matched local information ablation supported the continuous conditioning signal (local NLL difference −0.20902, 95% interval [−0.22794, −0.19114]). Macro terminal three-window success rose from GO1's 355/3032 trajectories (11.71% pooled) to 715/3032 (23.58% pooled). Equal-participant means are 11.61% and 23.49%, respectively. These two aggregation schemes are deliberately not interchanged. Full natural-motion retention was unresolved. [Ledger: `CE1.*`]

CE2-T added interval/time-target structure while preserving the CE1 parent and the original terminal definition. Its macro comparison reused the first 18 increments and changed only the final six. Pooled terminal success progressed from 715/3032 (23.58%) to 1017/3032 (33.54%, point inheritance), 1214/3032 (40.04%, interval), and 1294/3032 (42.68%, temporal); the final equal-participant mean is **42.90%**. The paired final-versus-CE1 difference was 19.41 percentage points [17.01, 21.82]. Overall 6/6 relative motion-retention checks passed against CE1, but stratified support was incomplete. Local time-conditioned versus masked-time NLL differed by only +0.00018 [−0.00196, +0.00307], so the task gain does not establish an additional likelihood gain from time input alone. [Ledger: `CE2T.*`]

### T2-S1, T2-J1, and T2-J2: spatial gain does not automatically preserve speed

T2-S1 investigated spatial conditioning independently from the same CE1 parent. Its local spatial-information ablation supported learning the target signal (NLL difference −0.39749 [−0.41592, −0.37993]). Macro spatial success increased strongly while sustained terminal speed decreased. T2-J1 subsequently investigated joint organization; T2-J2 tested a more explicitly joint local executor.

The following table uses **equal-participant means**, n=22, on the original 379-query macro cohort, with eight generated members per query. It is not the later external-request cohort.

| Version / role | Spatial success | Terminal three-window speed success | Joint success |
|---|---:|---:|---:|
| CE1 continuous speed executor | 5.36% | 23.49% | 2.54% |
| T2-S1 spatial branch | 56.28% | 17.02% | 12.27% |
| T2-J1 main joint organizer | 86.28% | 26.69% | 24.67% |
| T2-J1 time-executor composition diagnostic | 25.00% | 42.28% | 12.78% |
| T2-J2 local joint executor | 89.77% | 25.70% | 24.41% |

T2-S1's spatial gain of 50.91 percentage points coexisted with a speed loss of 6.48 points [−8.41, −4.67]. T2-J1 showed that joint mid-level organization could recover much of the tradeoff. However, its time-executor composition diagnostic retained 42.28% speed success with only 25.00% spatial success: separately useful modules were not interchangeable without testing their interaction.

T2-J2 improved local joint success from 47.46% to 49.71% on 295 supported views from 18 participants, but this did **not** transfer to a reliable macro joint gain. Against T2-J1, macro terminal speed changed by −0.99 points [−1.73, −0.25], and joint success by −0.26 [−1.03, +0.47]. Its archived conclusion is `LOCAL_JOINT_GAIN_WITHOUT_MACRO_TRANSFER`. Passing 6/6 relative motion checks against that immediate parent did not establish equivalence to natural human movement. [Ledger: `T2S1.*`, `T2J1.*`, `T2J2.*`]

## 3. Event persistence and learned temporal continuity

Behavioural audits separated “ever reached the target” from “held it and completed the return.” Event-driven execution retained state until success, timeout, or subsequent recovery; it exposed continuity and persistence failures hidden by endpoint-only evaluation. The later **EVENT_IID** reference is a learned, history-conditioned autoregressive executor under an event policy. “IID” concerns the sampling noise treatment; it does **not** mean a memoryless trajectory model, a traditional untrained baseline, or independent generated motion increments. Earlier BVA2 event results used a 7.2-second protocol; later MCL return tasks use 8.4 seconds, so their percentages are not the same experiment. [Ledger: `EVENT.report`, `MCL3L.EVENT_IID.*`]

MCL2 learned a joint density over six X/Z increments: a 12D Gaussian mixture with component covariance spanning time. Its matched DIAG_FIT variant retained joint means and a shared mixture component while restricting covariance to six 2×2 blocks; FULL_FIT added component-level cross-time covariance. This isolates a particular form of temporal dependence, not “time versus no time.” FULL_FIT improved held-out block NLL versus DIAG_FIT by −2.83735 [−3.16211, −2.41134].

The primary continuity defect was the per-path average of `max(jerk / inner-training human J99 − 1, 0)`, then averaged over members, original queries, participants, and training seeds. It is a **dimensionless abnormal-tail burden**, not a universal human smoothness score. The original macro EVENT_IID value was 0.01458537. FULL_FIT reduced it by 79.76%, but lost substantial task control. DIAG_FIT reduced it by 4.65%; FULL_TRANSFER by 84.29%. The bounded flow fallback worsened it. That fallback had a specific restrictive capacity/log-determinant budget; its failure does not refute arbitrary flow models.

The MCL2 human-reference comparison also resisted a simple “smoother is more human” interpretation: FULL_FIT improved jerk W1 (8.7493 versus EVENT_IID 9.7274), while worsening speed W1 (0.09046 versus 0.07815) and Cartesian path energy score (0.07869 versus 0.06609). This was not deterministic collapse: endpoint diversity increased, while control deteriorated. Overall, only 14/24 frozen gates passed. [Ledger: `MCL2.*`, `MCL3L.FULL_FIT.*`]

MCL3-L tested selective control-knowledge transfer, with matched direct, selective, and imitation objectives in two covariance architectures. FLEX_SELECTIVE recovered spatial control versus FULL_FIT, and its matched advantage over FLEX_DIRECT was 25.22 points [22.44, 27.78]. It retained strong tail reduction but still passed only 14/24 gates. Human 12D NLL worsened versus FULL_FIT by +0.23195 [+0.05634, +0.44351]. Preserving component correlation is not the same as preserving total mixture covariance or human conditional randomness. [Ledger: `MCL3L.*`]

## 4. Recovering task control without hiding dynamic costs

These rows use the **original macro cohort and its legacy chord-speed criterion**, not the later path-consistent criterion. Gate counts summarize conjunction failures and must not be interpreted as a model ranking or a continuous quality score.

| Candidate | Spatial success | Legacy terminal speed | Legacy joint success | Frozen gates passed |
|---|---:|---:|---:|---:|
| EVENT_IID learned baseline | 90.34% | 26.96% | 25.67% | Reference |
| MCL2 FULL_FIT | 32.51% | 17.95% | 7.03% | 14/24 |
| MCL3-L FLEX_SELECTIVE | 61.49% | 21.96% | 14.55% | 14/24 |
| MCL4 DENSE | 69.23% | 24.11% | 17.92% | 19/24 |
| MCL5 POSITION | 100.00% | 24.41% | 24.41% | 21/24 |
| MCL6 EARLY | 99.94% | 15.46% | 15.46% | 17/24 |

MCL4 introduced actual-prefix feedback into the frozen temporal packet and learned task-related correction. The DENSE fallback added absolute process-error supervision under a frozen trigger. It recovered speed-return and LOW-cycle behaviour and reached 19/24 gates; its abnormal macro jerk burden was 0.00182133, 87.51% below EVENT_IID. Its spatial improvement over the TASK variant was 5.78 points [4.49, 7.13]. Human NLL and remaining motion/probability requirements still prevented replacement. Simply replanning more frequently was not a substitute for this tested mechanism.

MCL5 used finite-noise position conditioning on the frozen parent. POSITION achieved 100% observed macro spatial success, but terminal-speed and joint-control limitations remained, as did an endpoint-diversity failure. Its burden **increased** from DENSE's 0.00182133 to 0.00286220: paired difference +0.00104087 [+0.00044710, +0.00171101]. Thus the 21/24 count cannot justify claiming it preserved all DENSE motion quality. The contingent JOINT fallback was not triggered; it must not be described as a completed new joint-training study.

MCL6 introduced 352 independently constructed external requests: 290 had empirical witness support under the frozen construction rules, and 62 were stress requests. A witness is not proof of physical feasibility or an observed human response to the instruction. POSITION retained 100% external spatial success but only 4.07% terminal-speed success. The frozen selection rule chose EARLY for its one outer diagnostic; it reached 17/24 gates and was not promoted. High ANNULUS chord-speed success (99.15% inner original, 98.29% inner supported external) motivated a path-speed audit: a small resultant displacement can coexist with excessive travelled distance. [Ledger: `MCL4.*`–`MCL6.*`]

## 5. MCL7: strong joint control, identified mechanism, incomplete human fidelity

MCL7 preserved the learned neural parents and investigated control mathematics over the **actual remaining task horizon**, rather than treating a six-tick local horizon as the entire deadline. It combined finite-noise Gaussian conditioning, a dynamics reference, soft chord-speed constraints, and a validity domain that also limits path speed. No neural retraining was performed. The exact algorithms, limited-support density treatment, and fallback mixture belong to the separate mathematical specification.

The frozen **inner** mechanism comparison below must not be mixed with outer results. The first two success columns use the stricter path-consistent joint criterion; all five arms failed the complete research screen.

| MCL7 inner arm | Original joint (path-consistent) | Supported external joint | Local 12D NLL (lower) |
|---|---:|---:|---:|
| HORIZON_POSITION | 23.30% | 2.99% | -45.2215 |
| HORIZON_JOINT | 96.45% | 81.06% | -26.3954 |
| HORIZON_VALID | 99.15% | 93.66% | -26.9217 |
| HORIZON_VALID_UNPOOLED | 99.57% | 96.51% | -32.3663 |
| HORIZON_VALID_NOFEEDBACK | 99.57% | 93.63% | -27.8390 |

This comparison supports several bounded conclusions. Moving from position-only to joint constraints greatly improves speed control but introduces a major human-density cost. Adding the validity domain improves joint control, yet does not remove that cost. Avoiding redundant early dynamics pooling improves local NLL and joint success. Disabling feedback reduces supported-external joint performance. These are tested engineering adaptations; they do not establish a uniquely correct cognitive or biomechanical model.

The selected `HORIZON_VALID_UNPOOLED` arm had **no fully eligible alternative** and was evaluated as `DIAGNOSTIC_OUTER`, not promoted. Outer original-macro spatial success was 99.92%; historical chord-speed success 99.45%; path-consistent speed/joint success 99.43%. Supported-external joint success was 95.95%, but stress joint success was only 23.75%; mixing these groups gives 84.62% over all 352 external requests. [Ledger: `MCL7.control.*`, `MCL7.inner.*`, `MCL7.outer_role`]

The constrained implementation declares a finite-volume numerical density with retained base-distribution support. Its reported constrained scores must not be described as an exact analytically normalized truncated Gaussian-mixture likelihood. Inner versus outer scores and 2D versus 12D likelihoods also have different evaluation contracts.

Human statistics and diversity prevent interpreting this as complete human-motion recovery. On descriptive matched macro summaries, generated versus recorded human instantaneous-speed medians were approximately 0.42575 versus 0.44265 L/s, and jerk p99 summaries 34.9874 versus 33.9554 L/s³. These are averages of per-path statistics, not a pooled population percentile or an equivalence test. LOW occupancy was 0.10006 versus 0.12802, and the longest LOW run 1.843 versus 2.711 ticks. Meanwhile, human 12D NLL was −29.3115 versus DENSE's −44.8029, and endpoint pair diversity was 0.02431 versus 0.08036 L. The outer protocol passed **21/24** original gates, failing return-jerk and two diversity conditions. A path-speed limit derived from the human reference is also part of the controller; passing that imposed limit is not independent evidence of human authenticity. [Ledger: `MCL7.human.*`, `MCL7.NLL.*`, `MCL7.diversity.*`, `MCL7.failed_original_gates`]

## 6. MCL8: continuous transitions and the return tradeoff

MCL8 investigated a training-free continuation policy around the MCL7 engine. Merely correcting the time horizon did not solve abnormal returns. The selected continuation law also releases an expired position constraint after failure while preserving the original deadline and failure outcome. This permits continued motion instead of indefinitely chasing an obsolete location. It does not relabel a failed task as successful. Neither neural weights nor optimizer updates were added.

The primary return comparison is the **strict, qualified 18-participant JOINT_RETURN cohort over the full 8.4 seconds**. The original 95% participant-bootstrap intervals are retained below:

| Full 8.4 s JOINT_RETURN, strict n=18 | MCL4 DENSE | MCL7 | MCL8 |
|---|---:|---:|---:|
| Normalized jerk-excess burden | 0.002519 [0.001267, 0.004062] | 0.064274 [0.036053, 0.093796] | 0.001542 [0.000564, 0.002797] |
| Complete return success | 40.49% [31.44, 50.30] | 96.18% [94.50, 97.76] | 89.12% [86.09, 92.10] |

![Aggregate MCL8 return tradeoff](figures/mcl8_return_tradeoff.png)

The burden reduction is `1 − 0.001541942 / 0.064273627 = 97.60%`. This is a ratio of the two point means, not a ratio confidence interval, a reduction of every jerk sample, or a whole-system naturalness gain. Complete return success falls by **7.06 percentage points** from MCL7. Its **89.12%** mean remains **0.88 points below the frozen 90% practical threshold**. The interval extending above 90% does not make that point-threshold condition pass. The broader 22-participant descriptive group has a different 87.05% completion rate and must not replace this strict-cohort result. [Ledger: `MCL8.F0071`–`F0074`, `F0093`–`F0095`, `F0111`–`F0113`, `MCL8.derived.*`]

The engineering tradeoff is meaningful: under this tested return policy, releasing an obsolete position constraint removes most abnormal tail burden while accepting additional complete-return failures. It can be useful for a demonstration that must keep moving and visibly report failure. It is unsuitable for claiming guaranteed return or suppressing failure states. Human comfort was not measured, and the reduction does not resolve short-horizon human NLL or stochastic-diversity deficiencies.

MCL8 retains the original-macro and supported-external control values above, but also retains MCL7's human NLL and macro endpoint/path diversity. It passes **22/24 original gates**; endpoint pair distance and Cartesian path diversity remain failures. In addition, the practical JOINT_RETURN condition remains failed. The official outcome is `NOT_ESTABLISHED` for the full prototype and `ORIGINAL24_GATES_NOT_ALL_PASSED` for formal science. No unified model pointer was promoted.

The longer saved execution evidence is valuable but must be labelled correctly:

| Saved continuous test | Paths | Participants | All tasks jointly successful | Evidence role |
|---|---:|---:|---:|---|
| 36 s | 352 | 22 | 73.86% | Descriptive development |
| 60 s dynamic requests | 352 | 22 | 64.20% | Descriptive development |
| 120 s stress | 64 | 4 | 46.88% | Unsupported small cohort |

For these saved long tests, MCL8's continuous law is identical to the MCL7 continuous reference. The manifest records `reused=true`, `reuse_kind=IDENTICAL_CONTINUOUS_LAW`, **zero newly generated MCL8 motion ticks**, and `independent_sample_claim=false`; 414,720 ticks of existing coverage are accounted for. The MCL7/MCL8 labels therefore identify aliases of the same samples in this comparison. They demonstrate saved continuous execution and its failures, **not an independent MCL8 improvement over MCL7**. The 120-second set has only four participants and is explicitly unsupported for population inference. [Ledger: `MCL8.long.*`, `F0196`, `F0203`, `F0210`, `F0269`–`F0271`]

The original audit-budget excess of **4.78125 CPU seconds** remains part of the research record. Subsequent authorized budget extensions completed verification; they did not retroactively erase that incident or change scientific thresholds. [Ledger: `MCL8.report`]

## 7. DEMO1: what the final 60-second integration actually establishes

The final demonstration generates a predefined 60-second ordinary-walking plan with the frozen engine: 25 requests of 2.4 seconds, one declared training seed, one declared stochastic seed, and all eight members retained. The plan was frozen before generation; member 0 was the predefined default, not selected for the best result. Across the eight members, all **200/200** task instances passed the declared engineering spatial and speed predicates. An exact generation repeat was verified; the resulting 9,600 accounted ticks include the repeat and are **not 16 independent members**. There were zero training calls. [Ledger: `DEMO1.*`]

Default-member travel was 40.7869 L over 60 seconds, with a mean speed of 0.67978 L/s. The all-member instantaneous speed maximum was 1.59789 L/s; successful requests do not imply uniformly mild derivatives. This planned example is a small engineering case, not a new participant cohort or evidence that arbitrary 60-second tasks succeed. The earlier cardinal-plan clips, including failures, remain available as reference evidence.

An actual Unity 6000.2.9f1 build03 real-time 60-second run recorded **3,602 frames**, all 25 tasks, no failure frames for that predefined default member, and Root mapping error below **10⁻⁶ scene units**. Fixed-heading versus movement-following paired runs preserved world positions and model time exactly. The movement-following view uses a causal past-motion estimate and a separate presentation filter; extra head rotation remains independently simulated. The final renderer does not enlarge displacement, accelerate playback, or alter the learned X/Z samples to make walking appear stronger. [Ledger: `DEMO1.Unity.*`, `DEMO1.heading_pair.*`]

Native 10 Hz motion and rendered-frame derivatives must remain separate. Piecewise-linear position playback preserves sample knots but concentrates derivative changes around those knots; frame jerk depends on the render timebase. Smooth camera yaw does not improve the underlying translation model's raw jerk. Successful CLI generation, deterministic replay, a visible Unity run, and an offline viewer establish **engineering delivery readiness within the tested contract**, not formal motion acceptance, live-device support, free-form language understanding, or cybersickness validity.

## 8. Technical motivation, alternatives, and verified references

The research follows established probability and control ideas, but its six-tick representations, conditioning combinations, and expiry rules are project adaptations. Their value rests on the comparisons above. References explain motivation; they cannot substitute for HVMF-specific evidence.

1. **Conditional stochastic learning.** Christopher M. Bishop, *Mixture Density Networks*, NCRG/94/004, 1994 ([official report](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/bishop-ncrg-94-004.pdf)). A network can predict a multimodal conditional density rather than a single average motion. This supports the MDN foundation; it does not guarantee temporal coherence, calibrated tails, or long-horizon control.
2. **Probability evaluation beyond target hit rate.** Tilmann Gneiting and Adrian E. Raftery, *Strictly Proper Scoring Rules, Prediction, and Estimation*, JASA 102(477):359–378, 2007, [DOI 10.1198/016214506000001437](https://doi.org/10.1198/016214506000001437), [author-hosted paper](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf). Proper scores motivate jointly assessing fidelity and spread. HVMF reports likelihood and energy scores alongside control; success alone cannot identify a good predictive distribution.
3. **Distributions over motion.** Alexandros Paraschos, Christian Daniel, Jan Peters, and Gerhard Neumann, *Probabilistic Movement Primitives*, NeurIPS 26, 2013 ([official proceedings](https://proceedings.neurips.cc/paper_files/paper/2013/hash/e53a0a2978c28872a4505bdb51db06dc-Abstract.html)). The work motivates trajectory distributions and probabilistic adaptation. HVMF's short learned mixture packets are an adaptation, not the same basis-function robot model; cross-block stability and HMD validity remain empirical questions.
4. **Constrained probabilistic adaptation.** Felix Frank, Alexandros Paraschos, Patrick van der Smagt, and Botond Cseke, *Constrained Probabilistic Movement Primitives for Robot Trajectory Adaptation*, IEEE Transactions on Robotics, online 2021 / volume publication 2022, [DOI 10.1109/TRO.2021.3127108](https://doi.org/10.1109/TRO.2021.3127108), [arXiv:2101.12561](https://arxiv.org/abs/2101.12561), [official experimental code](https://github.com/argmax-ai/constrained-promps). It provides a principled alternative for adapting distributions subject to constraints. HVMF does not claim to implement its KL optimization unchanged or inherit its robotics results.
5. **A recent autoregressive alternative.** Kaifeng Zhao, Gen Li, and Siyu Tang, *DartControl: A Diffusion-Based Autoregressive Motion Model for Real-Time Text-Driven Motion Control*, ICLR 2025, [arXiv:2410.05260](https://arxiv.org/abs/2410.05260), [official implementation](https://github.com/zkf1997/DART). History-conditioned motion primitives and explicit spatial control support investigating sequential generation. Full-body text-conditioned motion differs from sparse 10 Hz HMD translation; no DART model was trained or shown superior on this cohort, and this handoff does not introduce an untested diffusion replacement.
6. **Smoothness is task- and representation-dependent.** Sivakumar Balasubramanian, Alejandro Melendez-Calderon, Agnes Roby-Brami, and Etienne Burdet, *On the analysis of movement smoothness*, Journal of NeuroEngineering and Rehabilitation 12:112, 2015, [DOI 10.1186/s12984-015-0090-9](https://doi.org/10.1186/s12984-015-0090-9). Its systematic smoothness analysis supports treating derivative summaries carefully, especially across different durations and movement types. It does not supply a VR comfort threshold for HVMF's jerk metric.
7. **Deterministic bounded-jerk control as an alternative, not a human model.** Lars Berscheid and Torsten Kröger, *Jerk-limited Real-time Trajectory Generation with Arbitrary Target States*, Robotics: Science and Systems, 2021, [arXiv:2105.04830](https://arxiv.org/abs/2105.04830), [Ruckig implementation](https://github.com/pantor/ruckig). It is relevant when hard kinematic control is the primary requirement. Replacing samples with a deterministic optimized path would change HVMF's stochastic motion distribution and require a separate comparison; it is not a justified hidden postprocessor.

Publication metadata, abstracts/full accessible pages, and the cited official repositories were checked during this handoff. No external implementation was executed here. Direct access to the CREATTIVE3D publisher HTML returned an access error in one attempt; its DOI, title, authors, journal, and date were corroborated by PubMed and publisher-indexed records. Repository inspection establishes availability and stated methods, not reproducibility of their advertised results. Literature review here does not create any authorization to redistribute third-party data, code, or weights.

## 9. How to interpret and extend the handoff

The usable contribution is a traceable chain from learned stochastic local motion through explicit goal organization to continuous execution, with a working generation and rendering contract. The evidence does **not** support a universal-best model claim. Stage 1 demonstrates a learned advantage over a traditional predictor; the later studies investigate control and continuity among learned parents and engineered probabilistic policies. Those are different comparisons.

The unresolved scientific priorities are conditional human realism and diversity under strong control, reliable returns without abnormal motion, performance on independently admitted data and genuinely external requests, and eventual perception/comfort validation. These are research gaps, not authorized new experiments or promises of an improvement. Full translation–rotation coupling, scene-level intent interpretation, and physical/physiological validation also remain outside the demonstrated contract.

For future work, preserve the frozen raw outputs, thresholds, cohort definitions, seeds, expiry/failure semantics, and diagnostic-versus-confirmatory labels. Evaluate any proposed change against the appropriate baseline and report failures alongside gains. Do not silently promote MCL8, combine incomplete branch assets, relabel existing long-sequence aliases as new evidence, or reinterpret the successful 60-second demo as population-level scientific acceptance.

The original portable package was sealed locally on 2026-12-06. The user subsequently authorized this independent collaboration branch; see [current handoff scope](HANDOFF_STATUS.md). This publication-status clarification does not change the research evidence, scientific acceptance or underlying data/asset rights.
