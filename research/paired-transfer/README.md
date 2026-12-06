# Paired Anima transfer toy

The incumbent is **paired cycle28**. Its generator has rank 16, a shared 256 × 4 particle bank, width-96 branches, alpha 8 and adapters on Q/K/V/O. Its per-position paired critic has two width-128 GELU layers, spectral normalization on all three linears, absolute candidate/neutral coordinates and common-noise sigma 0.15. This is the configuration that ranked first on the Bad Intent image panel and failed Studio’s confirmation check. [Original real results](https://github.com/HyperGAN/particle-sliders/blob/main/docs/FORMULATION_LEADERBOARD_PAIRED.md)

## One score to maximize

The toy measures the path from OFF through half strength to the selected full strength. Each scene starts with one latent and one neutral context. The frozen teacher supplies two targets by editing the same context token to half and full dose, then taking four Euler steps. The trained adapter gets the neutral context on each draw. All comparisons use the final latent.

For each dose, let **t** be the teacher change from OFF and **d** the adapter change from OFF. Project **d** onto **t** to measure how much of the intended edit the adapter produced.

```
g = dot(d, t) / squared_norm(t)
effect = max(0, 1 - abs(1 - g))
match = 1 / (1 + squared_norm(d - g*t) / squared_norm(t))
dose = effect * (0.9 + 0.1 * match)
scene = 100 * (half_dose + 2 * full_dose) / 3
```

The **toy score** is the mean scene score across the four equally represented families. A perfect transition scores 100. An unchanged output scores zero. When the intended edit is exact and orthogonal drift has the same energy as the edit, the dose scores 95. The full endpoint receives two-thirds of the weight. Collateral motion discounts each dose by up to 10%. Those weights are design choices for this experiment.

For each run the adapter trains on 64 scenes with native velocity targets along both neutral and edited trajectories. It selects one gain on a separate 64-scene calibration set and receives one score on 128 held-out scenes. All candidates for a given seed share the backbone, data, training draws, gain grid and evaluation sets. The optimizer sees only the stock adversarial game. Each run uses the product’s full paired generator and critic with a random one-block Cosmos backbone, batch 2, 448 updates, schedule horizon 1,024, G/D/bank rates 0.00075/0.009/0.03, response scale 1 and RAW weights.

## Run the search

From the Anima repository root, use its native PyTorch/Diffusers environment with ParticleGAN 0.16.2 and the pin-removed core used by the Studio comparison.

```sh
export PYTHONPATH="$PWD:/path/to/comparison-libs"
python research/paired-transfer/search.py --output /path/to/results --gpus 0 1 --per-gpu 8
```

Round one changes one setting at a time from the incumbent. Round two tests neighbors of the best measured setting, including a change of pair coordinates. Both rounds rank by mean toy score across the same three development seeds. The best distinct challenger and incumbent are then run on five fresh seeds. The challenger is confirmed if its mean score increases and it improves on at least four of the five paired seeds. Each receipt binds its architecture, data seed, calibrated gain, component scores and final score. The search verifies prior results on restart and records its selection in `decision.json`.

## Real transfer

Run the paired incumbent and the finalist through the sliders.ntcai.xyz Studio training worker. Submit the same phrase and provider for both arms of each comparison. Studio freezes one set of teachers, targets and evaluation scenes per phrase. On each arm, the ordinary Studio search chooses strength on a separate calibration panel.

The primary real measure is **effect gain** in points. Subtract each held-out image's OFF effect rating from its ON rating, take the mean across scenes in the ranking and confirmation panels, then multiply by 100. Each scene must have both ratings in both arms. Report each slider separately and weight sliders equally when reporting an overall mean. Scene match, image structure and Studio release qualification remain visible alongside effect gain. The native endpoint measures OFF to the selected strength. The toy additionally measures the midpoint.

In the original Bad Intent trial, paired cycle28 gained 70.17 points and gmix gained 63.33 across the six held-out scenes. Paired led on all six at the strengths Studio selected (2.37 and 1.59 respectively). On the three calibration scenes gmix gave a stronger mean effect at each of the eleven common numeric strengths. A tuned endpoint win and gain per unit of knob travel are distinct measurements.

### Spatial competition at fixed mask mass

`simplex_mask_screen.py OUTPUT VALIDATION COMPONENT_RESULTS` screens a signed-caption generator
whose 16 mask entries average to one per scene. A learned mixture interpolates between a uniform
mask and spatial softmax shares from the signed row and column logits. The uniform control keeps
the caption gain and displacement trainable. Both new masks start flat. The signed sigmoid baseline
also retrains on the same scenes. After a qualifying two-backbone quadrant screen, the runner
trains all three arms on all three effects across five disjoint backbones. The training field
pairs, neutral caption inputs and native located transition score are shared across arms.

`neutral_caption_geometry.py OUTPUT` estimates the response Jacobian on 32 neutral training scenes, calibrates the response magnitude on 16 other neutral scenes and measures variation on the final 16. It compares an inverse-square-root caption transform to the identity, diagonal scaling and a rotated transform with the same eigenvalues. It records finite native response variation by direction and by scene. This measurement uses only unedited inputs.

`caption_stock_screen.py OUTPUT NEUTRAL_RESULTS` compares four parameterizations of the same physical shared caption edit. An immutable anchor preserves the initial prediction, and the same neutral-only map acts on the direct edit and the routed particle branch. The first 50 stock optimizer updates measure the physical direction learned on the constant effect. The candidate advances to the longer fit only if it improves caption-direction cosine by at least 0.05 over identity and the isospectral rotation on both backbones. The benchmark score still comes from native held-out effect transitions.
