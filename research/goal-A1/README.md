# A1 Anima study

The central image recipe records the decision and thresholds. These tools use Anima's training, strength search, structural gate and working Boss score. The budget for new judgments is $0.

- `panels/*-development.json` records the four scalar-search cases and the development comparison panel. Final Boss uses the four search and eight ranking characters in the retained working-score board. The anime lists come from the bundled adult study. The native trainer retains its own regression and rate-screen cases.
- `panels/*-held-out.json` reserves eight different prompts and render seeds per concept. The held-out comparison uses the same development alpha-search prompts and a distinct output root. Open held-out renders only after freezing the design and RAW selection.
- `train_seeded.py` forwards the selected training seed at the product's actual train call. Start each arm with its own qualified manifest and frozen target data under a new output directory. Supply already retained success receipts with repeated `--jev-cache PATH` and `--mercury-cache PATH`. Include any desired per-attempt retry directories explicitly. An absent answer stays unmeasured. The wrapper prohibits collection and outgoing judge requests.
- `parse_run.py` verifies a completed run's selected RAW, constant strength, image bytes and objective. Each score list has one training seed. Its OFF and ON arrays are the matched per-image effect readings. The working Boss panel score also uses structure, recolor and repeated-design measurements. The stock outcome holds the teacher cache fingerprint. The stock training configuration's `data` field identifies the manifest.
- `audit_board.py` reconstructs five recorded historical rows from RAWs, PNGs, per-case readings and both image orders. It independently calls the current product scorer against the immutable cached requests. Any missing response makes that second score unavailable. The output includes its missing keys.
- `audit_schedules.py` checks the original anime constant, early and late schedule grid against its matched case readings and resolved ten-step gains.
- `check_entry.py` runs the stock calibration and OFF scoring on archived development images. It checks whether each frozen teacher manifest matches the current runtime and teacher configuration.
- `verify_off.py` attaches the released Final Boss RAW through its product-certified replay, checks the known reference PNG and compares two zero-strength renders with their stored OFF bytes.

From this checkout, use the pinned product environment and the host GPU lease for rendering or training. The retained board audit uses CPU and needs its archived campaign tree. The seeded runner requires the same native runtime, authentic frozen teacher manifest and qualified cache as the product. A nonzero return on unanswered checks preserves incomplete work.

```sh
python research/goal-A1/audit_board.py "$A1_CAMPAIGN"
python research/goal-A1/verify_off.py "$A1_MODEL" "$A1_RAW" "$A1_CAMPAIGN/cohort-retest/panels.json" --runtime-product "$A1_CERTIFIED_CHECKOUT"
python research/goal-A1/train_seeded.py --seed 1 --panel development \
  --vibe 'Final Boss' --model-dir "$A1_MODEL" --out "$A1_ARM" --device cuda:0 \
  --boss-targets late-cues --steps 192 --g-lr .00075 --d-lr .009 --particle-lr .03 \
  --jev-cache "$A1_CAMPAIGN/cohort-retest/judgments" \
  --jev-cache "$A1_CAMPAIGN/working-metric/judgments" \
  --mercury-cache "$A1_CAMPAIGN/working-search/drawing-receipts"
```

## Jev-only follow-up

The December 2 follow-up uses a separate state directory and the live Jev 1.14 catalog tariff. Index the archived campaigns with `jev_followup.py index --state DIR --archive VOLUME` before evaluating new images. `boss-off` reads the four missing request keys from the original A1 entry receipt. `anime` runs the product’s fixed 192-update study at the registered 1990s-anime rates, using its 256-update optimizer horizon and the A1 development panels. Use a separate output root per training seed. Share the prepared teacher targets and validation images between seeds.

Each call first looks up a matching cached request and response. One SQLite journal covers all units and subprocesses. An attempt reserves the full published image-request token ceiling before it can reach the network. Unsettled requests retain the reservation. Completed usage releases the excess. The attempt and USD limits apply across failures and restarts. Use `jev_followup.py summary --state DIR` to inspect charges and outstanding liability. The historical Boss working-score control still needs retained Mercury tile responses.

Use `boss-admission` with `--boss-targets late-cues --prepare-only` to check Final Boss teacher and masked-target admission under the current runtime. Use `compare_prepared.py ARCHIVE CURRENT` to verify matched teacher images, validation OFF images, embeddings and frozen field bytes for the base target caches.
