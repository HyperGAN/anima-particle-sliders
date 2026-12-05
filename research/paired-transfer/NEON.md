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
