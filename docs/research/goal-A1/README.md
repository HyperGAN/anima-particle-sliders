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

## Native fits

| Anime training seed | Updates | Constant alpha | Matched confirmation gain | Published reference |
| --- | ---: | ---: | ---: | ---: |
| [1](native-anime-seed-1.json) | 192 | 1.125 | +0.16167 | +0.20500 |

Seed 1 passed all four integrity checks at updates 48, 96, 144 and 192. A 16-strength search on its frozen RAW selected alpha 1.125. Three of the four separate confirmation cases improved. The four-case mean fell 0.04333 below the published reference on identical OFF images, so the product kept the reference. The optimizer horizon was 256 updates.

Seeds 2 and 3 and current-runtime Final Boss late-cue preparation are awaiting shared GPU leases. The historical Boss control at update 48 still lacks 32 of its 64 Mercury tile receipts. The reserved A1 held-out panel remains unopened. [Research driver](../../../research/goal-A1)

## Replay

From the product checkout with its pinned core installed, run the following command to verify the published Boss responses and spending journal offline.

```sh
python research/goal-A1/replay_followup.py docs/research/goal-A1
```

Where the original and regenerated anime run directories are available, append `--anime-caches ARCHIVED CURRENT` to repeat the file-level field and image comparison.
