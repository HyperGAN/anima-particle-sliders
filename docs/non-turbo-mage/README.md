# Non-Turbo Anima mage preview

The guided mage adapter at update 112 changed the clothing in eight held-out scenes when concentrated in the first 15 of 35 denoising steps. Mean mage intensity rose by **0.675** over OFF, compared with **0.025** when the same dose was spread uniformly. Both renders used the same checkpoint, prompt, seed and prepared 512 × 512 DPM++ 2M profile with CFG 4.5 and shift 3.

| Strength | Mean effect over OFF | Working cases | Panel result |
| --- | ---: | ---: | --- |
| Constant 0.25 | +0.025 | 0/8 | Failed |
| 1.2523364653409503 for steps 1–15, zero for 16–35 | +0.675 | 2/8 | Unmeasured |

The confirmation threshold was four working cases. Three early-steered images passed the structural check and five had ambiguous readings. The outfits also tended to share a purple and black palette. This is an experimental replay for this RAW checkpoint. The manifest includes every prompt, seed, PNG digest, sigma, effective gain and per-case reading. [Replay manifest](replay.json)

![Eight matched scenes. Each row shows OFF, constant strength, and early strength from left to right.](comparison.jpg)

## Follow-up on separate scenes

Two of four schedules passed the four search scenes. The stronger of those two applied 0.78 for the first 20 steps, giving a mean effect of +0.590. On four separate ranking scenes it reached +0.510 against +0.028 at equal-dose constant strength. The print-shop and café drawings had ambiguous structural readings. One case met the working threshold, two were required, and the schedule remains unqualified. The manifest includes the four search schedules and both ranking renders for each case.

## Reproduce the vineyard image

Run from the Anima checkout with its pinned inference environment, the matching prepared non-Turbo model and the mage RAW at update 112. Set `MODEL` and `RAW` to their paths. For the standalone bundle set `REPLAY` to the extracted `replay.json` and `RAW` to the extracted `mage-raw112.safetensors`.

```sh
set -eu
REPLAY=${REPLAY:-docs/non-turbo-mage/replay.json}
test "$(sha256sum "$RAW" | cut -d' ' -f1)" = "$(jq -r .raw_sha256 "$REPLAY")"
python -m release_tools.infer \
  --model "$MODEL" --adapter "$RAW" --format particles \
  --width 512 --height 512 --strength 1 \
  --prompt "$(jq -r .cases.vineyard.prompt "$REPLAY")" \
  --seed "$(jq -r .cases.vineyard.seed "$REPLAY")" \
  --step-gains "$(jq -c .gains.early "$REPLAY")" --output vineyard-early.png
test "$(sha256sum vineyard-early.png | cut -d' ' -f1)" = "$(jq -r .cases.vineyard.sha256.early "$REPLAY")"
```

For the constant comparison use `.gains.constant` and the corresponding `.sha256.constant` digest. The CLI saves the sampling profile, sigma grid and effective strengths beside each PNG.
