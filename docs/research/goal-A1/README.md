# A1 follow-up on Anima teacher admission and development scoring

On December 2, four Jev readings completed the archived Final Boss OFF panel. The current Anima runtime also reproduced the registered 1990s-anime teacher fields. The original A1 adoption decision is recorded separately. [Original A1 report](https://github.com/HyperGAN/particle-sliders/pull/437)

| Completed measurement | Result |
| --- | --- |
| Final Boss development OFF replay | All 28 required Jev decisions verified, up from 24. All 12 images have a passing structural check and an effect reading. |
| Anime teacher image pairs | All six selected pairs match the archived neutral and positive PNGs byte-for-byte. |
| Anime target cache | All 120 records match in tensor bytes, dtype, shape, timestep, position and trajectory. Both embeddings match for each of the six shards. |
| Anime validation OFFs | All four rate, four alpha-selection and four confirmation cases match the archived OFF image for the same prompt and seed. |

The four Jev responses cover the stationer, botanist, guide and seamstress. Across all four, the provider returned 4,704 input tokens and an estimated cost of $0. Applying the live input tariff of $0.042 per million tokens gives a conservative upper bound of $0.000197568. No Mercury requests were dispatched. [Image-level results](boss-off.json) · [Request accounting](accounting.json) · [Captured tariff](jev-tariff.json)

The anime run regenerated the inputs under product commit `9f0e1879d6645ca1afdbb56704a156ffa4939dca`, core commit `f9418834c71c65f85ccddfd9ba501d3741882cbb` and ParticleGAN 0.12.0. The runtime identity and cache fingerprint changed. The comparison reads both sets of shard and image files, verifies their hashes, and compares their contents. [Preparation evidence](native-anime-preparation.json) · [Comparison code](../../../research/goal-A1/compare_prepared.py)

## Pending measurements

Fresh anime fits for training seeds 1, 2 and 3 use this cache and the registered rates. Each fit has a 192-update budget and the product’s 256-update optimizer horizon. Each RAW gets its own constant-alpha search and four matched development confirmation cases. Current-runtime Final Boss late-cue preparation is separately queued. The historical Boss control at update 48 still lacks 32 of its 64 Mercury tile receipts. The reserved A1 held-out panel remains unopened. [Research driver](../../../research/goal-A1)
