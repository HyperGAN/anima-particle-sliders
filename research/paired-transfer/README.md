# Paired Anima transfer toy

The incumbent is **paired cycle28**. Its generator has rank 16, a shared 256 × 4 particle bank, width-96 branches, alpha 8 and adapters on Q/K/V/O. Its per-position paired critic has two width-128 GELU layers, spectral normalization on all three linears, absolute candidate/neutral coordinates and common-noise sigma 0.15. This is the configuration that ranked first on the Bad Intent image panel and failed Studio’s confirmation check. [Original real results](https://github.com/HyperGAN/particle-sliders/blob/main/docs/FORMULATION_LEADERBOARD_PAIRED.md)

## One score to maximize

Each scene has three four-step Euler trajectories from the same initial latent. OFF uses neutral context. The target uses the same frozen backbone with a known edit to one context token. ON uses the trained adapter on the neutral context. All measurements use the final latent. For each scene let **t** be target minus OFF, **d** be ON minus OFF, and **g** be their dot product divided by the squared norm of **t**. The scene score is

```
effect = max(0, 1 - abs(1 - g))
match  = 1 / (1 + squared_norm(d - g*t) / squared_norm(t))
scene  = 100 * effect * match
```

The **toy score** is the lowest mean scene score among four equally sized scene families. A perfect target scores 100. An unchanged scene scores zero. A correct edit with equally energetic orthogonal drift scores 50. The match term measures collateral movement in latent space. Studio judges rendered images in the real transfer experiment.

For each run the adapter trains on 64 scenes with native velocity targets along both neutral and edited trajectories. It selects one gain on a separate 64-scene calibration set and receives one score on 128 held-out scenes. All candidates for a given seed share the backbone, data, training draws, gain grid and evaluation sets. The optimizer sees only the stock adversarial game. Each run uses the product’s full paired generator and critic with a random one-block Cosmos backbone, batch 2, 448 updates, schedule horizon 1,024, G/D/bank rates 0.00075/0.009/0.03, response scale 1 and RAW weights.

## Run the search

From the Anima repository root, use its native PyTorch/Diffusers environment with ParticleGAN 0.16.2 and the pin-removed core used by the Studio comparison.

```sh
export PYTHONPATH="$PWD:/path/to/comparison-libs"
python research/paired-transfer/search.py --output /path/to/results --gpus 0 1 --per-gpu 8
```

Round one changes one setting at a time from the incumbent. Round two tests neighbors of the best measured setting, including a change of pair coordinates. Both rounds rank by mean toy score across the same three development seeds. The best distinct challenger and incumbent are then run on five fresh seeds. The challenger is confirmed if its mean score increases and it improves on at least four of the five paired seeds. Each receipt binds its architecture, data seed, calibrated gain, component scores and final score. The search verifies prior results on restart and records its selection in `decision.json`.

## Real transfer

Run the finalist and the paired incumbent through Studio on the same Bad Intent teachers and evaluation scenes. The primary real transfer score is 100 times the smaller of the held-out ranking and confirmation means, using each model’s strength selected on the separate search panel. Studio also reports whether each arm satisfies its release criteria. The previous paired run scores 21.33 under this definition. Compare the new head-to-head on its own measurements and record a negative transfer if the challenger scores lower.
