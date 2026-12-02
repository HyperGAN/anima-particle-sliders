# Native Anima follow-up on 1990s anime and Final Boss

Three independent 1990s-anime fits averaged **+0.16167** in matched confirmation gain, with sample SD **0.05417** across training seeds. The published reference scored **+0.20500** on the same four OFF images. The current runtime also reproduced the eight-pair Final Boss late-cue targets. [Original A1 decision](https://github.com/HyperGAN/particle-sliders/pull/437)

## 1990s-anime development comparison

Each fit used the same six verified teacher pairs and frozen fields, generator rate 0.000375, critic rate 0.018 and particle rate 0.03. Each completed 192 native updates on a 256-update optimizer horizon with weight EMA disabled. The stock search selected one constant alpha per frozen RAW on four development images, then measured it on four separate confirmation images. All 12 quarterly checks and all three confirmation panels passed the structural gate. [Matched images and case gains](samples.md) · [Three-seed comparison](native-anime-comparison.json)

| Training seed | Constant alpha | Strengths evaluated | Confirmation ON − OFF | Difference from reference | Product decision |
| --- | ---: | ---: | ---: | ---: | --- |
| [2](native-anime-seed-2.json) | 2 | 17 | +0.21583 | +0.01083 | Exceeds reference |
| [1](native-anime-seed-1.json) | 1.125 | 16 | +0.16167 | -0.04333 | Retain reference |
| [3](native-anime-seed-3.json) | 0.96875 | 12 | +0.10750 | -0.09750 | Retain reference |

Seed 2 exceeded the reference by 0.01083. Across all three fits, the mean was 0.04333 below the reference. The reference remains the product default. The seed SD measures variation between fits on the same four cases. The reserved A1 held-out panel remains unopened.

## Current-runtime teacher and OFF replay

| Verified input | Native result |
| --- | --- |
| Anime teachers | Six neutral/positive image pairs and both prompt embeddings per pair matched the archive. |
| Anime target fields | All 120 records matched in tensor bytes, dtype, shape, timestep, trajectory and position. All 12 validation OFF images matched. |
| Final Boss teachers and targets | All 8 teacher pairs matched their registered mattes. All 160 corresponding base field records and all 160 late-cue records matched the archived records. |
| Final Boss development OFFs | All 12 current OFF PNGs matched their archived counterparts. The four new Jev effect readings brought exact replay from 24/28 to 28/28 decisions. All 12 images have a passing structural check and effect reading. |

The native runs used Anima product baseline `9f0e1879d6645ca1afdbb56704a156ffa4939dca`, core `f9418834c71c65f85ccddfd9ba501d3741882cbb` and ParticleGAN 0.12.0. Each cache received a new fingerprint because its runtime identity changed. The Boss comparison uses the eight current teacher pairs and the eight-pair late-cue repair archive. The historical released Vibe12 late-cue cache had 12 teacher pairs. [Anime preparation](native-anime-preparation.json) · [Boss preparation](native-boss-preparation.json) · [Boss OFF readings](boss-off.json)

A fresh Final Boss working-score ranking remains unmeasured. New ON images require their own registered Mercury tile judgments. The historical RAW48 control also lacks 32 of its 64 tile receipts.

## Jev accounting

All 459 new Jev attempts succeeded and used 566,207 input tokens. The provider returned an estimated cost of **$0**. The tariff-based upper bound was **$0.023780694**. The allocation was $5 and 22,000 attempts. Exact cached decisions were reused, including every decision needed for current Boss teacher preparation. No Mercury requests were sent. [Per-attempt ledger](accounting.json) · [Native responses](native-jev-responses.jsonl.gz) · [Captured tariff](jev-tariff.json)

| Unit | New attempts | Provider estimate (USD) | Upper bound (USD) |
| --- | ---: | ---: | ---: |
| Four missing Boss OFF readings | 4 | 0 | 0.000197568 |
| Current Boss preparation | 0 | 0 | 0 |
| Anime seed 1 | 160 | 0 | 0.008296134 |
| Anime seed 2 | 174 | 0 | 0.00900564 |
| Anime seed 3 | 121 | 0 | 0.006281352 |

## Replay

From the product checkout with its pinned core installed, verify every successful new Jev response, the cost totals and the published confirmation PNGs and gains offline.

```sh
python research/goal-A1/replay_followup.py docs/research/goal-A1
```

With the native run directories available, append `--anime-caches ARCHIVED CURRENT` to repeat the anime field comparison. Append `--boss-caches ARCHIVED_BASE ARCHIVED_LATE_CUE CURRENT` to repeat the Boss comparisons. [Comparison code](../../../research/goal-A1/compare_prepared.py) · [Research driver](../../../research/goal-A1/jev_followup.py)

The clean checkout passed all 98 focused tests. The broader suite had three stock failures and 23 failures in the separate HNDL installation checks when exercised from this environment. Each failure reproduced on the original A1 research commit. [Test counts and case IDs](verification.json)
