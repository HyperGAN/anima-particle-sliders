# Three-effect matched study

NanoGPT’s `google/gemini-4-neon` proposed testing whether a slider learns scene-dependent effects. Width 512 had gained 0.739 development points on the original constant-edit toy and then lost 0.057 points to width 128 on five fresh seeds.

## Independent sliders

Each fit learns one effect with one adapter. A matched seed fixes the random one-block backbone, scene composition, initial noise, train/calibration/evaluation split and row schedule. The training split contains 64 scenes, calibration contains 64 and evaluation contains 128. Each split has equal numbers of single, two-subject, wide and cluttered scenes. Calibration and evaluation teacher trajectories are materialized before the first optimizer step.

| Effect | Teacher |
|---|---|
| Constant | Shift four coordinates of the first context token by a fixed vector. |
| Context-gated | Scale the same shift by a smooth function of the norm of a separate neutral context token. |
| Quadrant | Apply the conditional velocity change only in one quadrant of the 4 × 4 field. Two coordinates of a neutral token identify the quadrant. |

For each seed and effect, the mean-square endpoint change on the training scenes is matched to the constant reference. The implementation checks RMS agreement to within 2.5% and freezes the scale for calibration and evaluation. The score measures agreement with the effect direction at half and full target dose, weighted 1 to 2, with at most a 10% discount for orthogonal drift. Each effect has equal weight in the overall score. Each panel also records results at gain 1.0. An exact teacher trajectory and an unchanged trajectory must score 100 and zero respectively.

## Matched experiments

All fits use the same cycle28 generator geometry, stock unified_v17 adversarial trainer, 448 updates, batch 2, RAW weights and sigma 0.15. All critic linears use spectral normalization.

| Arm | Change from baseline |
|---|---|
| Baseline | Width-128 per-position paired MLP, alpha 8. |
| Spatial critic | Concatenate site features with their 2 × 2 tile mean before the second linear and GELU. A nonlinear readout can use the interaction before the final spatial mean. Concatenating only at the final linear would largely average the pooled features back to their global mean. |
| Stabilized generator | Apply non-affine LayerNorm only to the router input and raise branch alpha from 8 to 16. The branch MLP still receives its original input. This is a combined treatment. |
| Shuffled neutral | Cyclically shift the neutral field across batch rows in both passes of the same critic. The paired reference remains available to the engine. Scores near baseline limit conclusions about the critic’s use of the neutral. |

The four recipes and two screening seeds, 4103 and 4201, run on each of the three effects, yielding 24 independent training runs. Only an architecture with three or more mean points of gain, a positive gain on both seed means and gains on at least two effects advances. The six selected gains must each fall in [0.5, 2.0]. Five new seeds test the top qualifying architecture for a mean improvement of at least 2.5 points and four positive seed means. The shuffled control is diagnostic.

For real transfer, compare the finalist with the paired baseline in Studio using the same teachers, updates, seeds, rendering profile and held-out scenes within each phrase. Report effect gain at dial 1.0 and at the arm’s selected strength. Keep each phrase’s product qualification and scene matching visible. A toy screen alone does not establish a product improvement.

```sh
python research/paired-transfer/neon_search.py --output /path/to/three-effect-results
```

## Second cycle

The combined normalized router and alpha-16 generator improved the localized quadrant score by 16.24 points and the three-effect mean by 5.13 points. It lost 0.45 on the constant effect and 0.39 on the context effect. All four architectures selected the maximum allowed quadrant gain of 5.0. The first screen therefore retained the baseline.

Neon recommended separating branch alpha from router normalization and extending calibration to 10. The next quadrant screen uses four recipes on seeds 5101 and 5209. The baseline keeps alpha 8 and the width-128 absolute paired critic. The scale control changes alpha to 16. The router-only arm normalizes the router inputs at alpha 8. The edit-critic arm receives candidate minus neutral, paired with neutral, at alpha 8. Each arm uses the same RAW budget, teacher fields, common noise and gain grid. Each recipe runs on both physical GPUs across its two seeds.

The primary score remains the calibrated half/full-dose score. An isolated change must beat baseline by at least 3 points and beat the scale-only control by at least 1.5 on both seeds to advance. Five independent seeds then test all three effects. Promotion requires a mean gain of at least 2.5, four positive seed means, and no mean loss greater than one point on either global effect. A selected strength of 10 still indicates a capped measurement.

```sh
python research/paired-transfer/quadrant_screen.py /path/to/quadrant-results
```

## Final bounded toy screen

The second cycle measured **68.95** for the baseline, **68.96** for alpha 16 alone, **68.82** for router normalization alone and **69.45** for edit coordinates on two fresh quadrant seeds. All arms selected gains from 5 to 7. The screen stopped both isolated candidates. This experiment used different seeds from the first cycle and omitted the combined router-plus-alpha treatment.

After reviewing those measurements, Neon proposed one final screen. The temporal critic receives the two sinusoidal features of the normalized native scheduler timestep alongside the site features in both passes of the paired encoder. The capacity control uses the same network with timesteps cyclically shifted across batch examples. The sequence-aware generator concatenates its projected token with the mean of its own sequence on the router input alone. The mean-input weights start at zero so its initialized routing agrees with the baseline. Each example retains its own sequence mean for both image and text projections.

The four arms use fresh matched seeds 6101 and 6203 on the quadrant effect, stock unified_v17 and the gain grid through 10. Either new architecture must beat the baseline by at least 3 points on both seeds and the shuffled-time control by at least 1.5 points on both. Any qualifying finalist must gain at least 2.5 points across all three effects on five new seeds, win four seed means, and lose at most 1 point on each global effect. If the screen fails, stop this toy search and decide transfer on native Studio evidence.

```sh
python research/paired-transfer/time_sequence_screen.py /path/to/final-screen
```

## Continued research on effect reachability

The paired width-128 critic and cycle28 generator remain the reference. The working solution target is a mean score of 95 out of 100 on five untouched seeds using an adversarially trained adapter. The exact teacher scores 100. Each effect has equal weight. Each run selects one dose on separate calibration scenes, then evaluates it at half and full strength on 128 held-out scenes.

The reachability screen compares the 448-update reference, the same generator and critic trained for 2,048 updates, and a 448-update candidate whose router sees its own projected token, sequence mean and four token-index features. All extra routing weights start at zero. A fourth arm trains the same initialized adapter against training velocity fields with AdamW and MSE for 2,048 updates. This supervised diagnostic supplies a measured example of what the geometry can learn. Falling short of a target in this finite optimization run cannot establish an architectural ceiling.

Run `research/paired-transfer/reachability_screen.py OUTPUT_DIRECTORY` with the study's Anima environment on two GPUs. The command seals its protocol, runs four fits per card, records held-out direction, amplitude and spatial leakage, and checks eligible adversarial candidates on five fresh seeds. A failed screen leads to another design review with Neon. Studio training proceeds independently.

## Spatial caption conditioning

The next parallel toy cycle adds a learned single-pass residual to the transformer's emitted velocity field. A 32-dimensional query combines the local output channels with six generic 2-D position features. Keys and values come from the neutral caption. The output projection starts at zero. The positive teacher, the identity of the effect and the desired spatial region are unavailable to this module. A same-parameter control permutes the coordinates independently for each caption. The original OFF output is preserved when no strength is active.

The four arms are the unchanged 448-update adversarial reference, the aligned and shuffled 448-update adversarial variants, and a 2,048-update supervised diagnostic of the aligned variant's reachability. The primary score, undisturbed held-out scenes and strength grid are identical to the budget study. The protocol in `spatial_text_screen.py` fixes new seeds and the independent confirmation criteria and measures spatial energy on held-out scenes. If the aligned adversarial arm advances, its matched confirmation budget uses the independently measured effect of 2,048 versus 448 updates.

## Caption order and conditional spatial edits

A counterfactual probe swaps the second and fourth neutral caption tokens at the same latent and timestep. In two 128-scene development panels this moved the toy teacher's selected quadrant in 101 and 105 cases. The frozen OFF response and the ordinary spatial-caption adapter were invariant to the swap within numerical precision. The diagnostic uses nonzero randomized adapter weights and the toy's original teacher rules. A counterfactual caption can have different token correlations from a sampled caption, so this probe tests access to order information and supplies no upper bound on scores for natural held-out scenes.

The next candidate gives caption keys and values four generic relative token-position features. A learned spatial gate multiplies their attention-weighted mixture. The null arm has identical parameters and initialization and gives every caption token the mean position feature. Neither variant receives teacher values or a requested edit region. The generator's new output projection starts at zero. Candidate and control use stock unified_v17, with a separate supervised reachability diagnostic.

Run `caption_order_probe.py FOLDER/order-check.json` and then `spatial_text_screen.py FOLDER BUDGET_STUDY --caption-order`. The latter verifies that aligned weights respond to reordering and the null preserves the symmetry before fitting on two new seeds. Its unchanged primary score, five fresh confirmation seeds and diagnostic localization requirements are recorded in the protocol. The optional `ANIMA_TOY_GPU_RESERVE_MIB` reserves device memory for simultaneous Studio workers; admissions on each GPU proceed independently.
