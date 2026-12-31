# Train a slider from a visual phrase

With [Anima 0.6.0](../../VIBE.md#review-teachers-across-scenes), use the
installed command to inspect a collection before training.

```sh
anima-vibe-phrase --vibe 'Soft evening light' --model-dir /path/to/anima-turbo-v11 \
  --out runs/soft-evening-light --gpu 0 --review-teachers --teachers-only
```

Keep `runs/soft-evening-light/teachers.html` private. It embeds images and
prompts. Repeat without `--teachers-only` to train. Both invocations use the
primary training lease, the usual memory limits and the same saved selection.

To run the same trainer from a source checkout, use the pinned Anima environment
and an empty run directory or the directory of an interrupted run.

```sh
python=$(command -v python)
export SLIDERS_ANIMA_MODEL=/path/to/anima-turbo-v11
product=$PWD
run_dir=$PWD/runs/soft-evening-light
mkdir -p "$run_dir"
cd research/post-training
ANIMA_POST_TRAINING_ROOT="$run_dir" ANIMA_POST_TRAINING_PRODUCT="$product" \
  ANIMA_POST_TRAINING_LEASE=training PYTHONPATH=. $python guard.py 0 ../vibe-regime/regime.py "Soft evening light"
```

For non-Turbo training, point `SLIDERS_ANIMA_MODEL` at the prepared regular model directory and use a fresh run directory. The trainer reads its sampler settings for teacher images, frozen paths, strength search and verification. [Prepare a non-Turbo model](../../VIBE.md#train-on-a-non-turbo-model).

A guided sampler multiplies the conditional edit by its CFG when it draws a picture, so the raw edit is that much smaller than Turbo's. A new non-Turbo run teaches the edit at the drawn size. The search uses `1 / CFG` as its starting gain. In `result.json`, `strength_unit` gives the size of one search unit and `alpha` gives the actual gain to apply. A fitted adapter can require a different gain to show the intended effect. `ANIMA_REGIME_GUIDED_TARGETS=0` keeps the raw edit. A run keeps the choice its targets were built with.

The strength search scores each strength by the mean ON minus OFF effect on the search scenes, weighted by image quality. A broken drawing rejects the strength. An uncertain structure reading does not.

For a character role such as "mage" or "pirate captain", `ANIMA_REGIME_SCENES=character` starts the run on fixed matched scenes: one person in one place, with only the clothing changed. The strength search and the held-out checks use people the slider never trained on.

The guard uses the active Python environment. Set `ANIMA_GPU_LOCK_DIR` to share GPU leases across jobs. The worker defaults to a 24 GiB RSS budget and a 2 GiB host reserve, configurable through `ANIMA_WORKER_RAM_GIB` and `ANIMA_HOST_RESERVE_GIB`. Historical post-training arms require their parent study under `ANIMA_PARENT_STUDY`.

1. The writer authors 24 teaching scenes and three matched treatments per scene. It favors single-character profiles and removes visual cues that would already suggest the target in the neutral caption. For a character role, the treatments change the same person's outfit, props or action in the same composition. The writer also authors independent neutral prompts for previews, strength search, ranking and confirmation. Prompt receipts are in `prompt-rewrites/`, and the finished prompts and seeds are in `spec.json`.
2. Unless the phrase has [fixed teaching requirements](#fixed-teaching-requirements), the trainer first renders and qualifies 16 starting images. Each needs intact structure, drawing quality of at least 0.5 and an OFF effect score of at most 0.35. It then renders three treatments for each qualified starting image at the same seed. A teacher needs an ON score of at least 0.75, positive gain, passing structure, drawing quality and scene match of at least 0.5. The trainer ranks admitted treatments by ON score and qualifies replacement starting images for any unfilled slots. After eight measured attempts with zero admissions, it lowers the ON cutoff by five percentage points and rechecks saved scores. `teacher-rounds.json` records the attempts, approved starting images and cutoff changes.
3. For each selected image, the target builder reuses its exact candidate prompt and seed alongside the neutral prompt at that seed. Existing fitted runs resume with their frozen target recipe.
4. Anima fits at the configured learning rates. At update 48 and the quarter checkpoints, it tests 0.75, 1.0 and 1.25 times the starting gain on up to two matched preview scenes. For CFG above one, a guided fit also tests twice the starting gain. A fit with unscaled targets also tests a gain of `1 / CFG`. It shows the strength with the highest measured vibe gain among intact probes. If the judge cannot measure a result, the preview reports the missing measurement. A run with unscaled targets and CFG above one prefers the lower `1 / CFG` probe in that case. Studio offers a Cancel action during training.
5. After committing the final RAW, the trainer applies the export policy and searches for a constant strength on the delivery copy. The default search selects the highest measured mean ON-minus-OFF effect across four search scenes with intact images. Weak effects can still be measured and ranked.
6. The trainer records whether the selected strength produced a clear effect on the search and held-out scenes. An unmet check or a missing reading leaves a qualification note. Studio still exports the RAW, available samples and measured strength. If the search has no intact measured setting, the bundle uses its starting gain and records that outcome in `use.json` and `result.json`.

To inspect a retained checkpoint with the same run and model environment, run `python research/vibe-regime/preview.py 48 0 0.2222222222222222` from the product checkout. The arguments after the update are native gains. The command works before a final export, uses the saved search scenes or watched scenes, and records the RAW hash and per-gain images in `preview/48.json`. Additional gains accumulate for the same checkpoint and scenes.

A resumed strength search repeats its original decision sequence using saved measurements. Confirmed damage remains recorded. Missing readings get another attempt when the run resumes. Once held-out checking begins, it keeps the selected RAW, sampler and native gain through qualification and publication. Training can also recover a missed preview from its committed RAW without another optimizer update. Versioned exports such as `result-112.json` point to the weights and sample sheet from that export generation. The current bundle is available at `slider/`.

To retry an unmeasured export, use the same run, model, provider and phrase with `research/vibe-regime/verify_export.py` under the GPU guard. This loads the published update’s RAW and frozen target settings. Held-out verification saves the selected OFF captions, seeds and images before rendering ON. A retry keeps those cases and finishes unanswered readings. Completed panels are reused when the model, RAW, gain, scenes, scoring questions and provider match. The saved images are checked by SHA-256. An interrupted publication can finish from its staged bundle. Studio’s **Continue** action uses this path when the source job has both a provisional export and its retained fit.

Teacher collection keeps approved starting images for treatment and keeps unanswered starting images for another reading at the same seed. A treatment attempt enters the cutoff batch on its first measured response, including a response recovered after an outage. Teacher rounds and strength probes reuse saved images after a judge outage. Resume the same run directory to finish the missing readings. New runs publish immutable directories under `slider-generations/` by atomically replacing the `slider` symlink. Migrating an existing real `slider/` or `targets/` directory requires filesystem support for atomic directory exchange. If the mount cannot exchange directories, copy the run with symlinks preserved to a supporting filesystem before attempting that migration.

| Setting | Effect |
| --- | --- |
| `NANOGPT_API_KEY` | Credential for the default prompt writer and image judge. Studio can supply its own run-scoped provider. |
| `ANIMA_PROMPT_MODEL` | Model used to write prompts for a new run. Defaults to `google/gemini-flash-latest`. |
| `SLIDERS_VIBE_TEACHER_BATCH_SIZE` | Measured scene attempts per admission batch (default 8). |
| `ANIMA_REGIME_TEACHING_SCENES` | Initial written teaching scenes (default 24, range 8–48). Held-out panels keep their original seeds. |
| `ANIMA_REGIME_TEACHER_PAIRS` | Required accepted pairs from distinct scenes (default 16, range 8–32 and at most the initial scene count). The trainer can author more scenes when it runs short of qualifying pairs. |
| `ANIMA_REGIME_REVIEW_TEACHERS=1` | [Review eligible pairs](#review-teachers-before-training) before freezing the targets of a fresh written-scene run. Off by default. |
| `ANIMA_REGIME_TEACHER_ROUNDS` | Optional cap for fixed-budget comparisons with a pinned teacher score. |
| `ANIMA_REGIME_BASELINE_SEEDS` | Maximum deterministic OFF seeds per evaluation prompt (default 4). Selection uses only OFF images. |
| `ANIMA_REGIME_BASELINE_REWRITES` | Maximum new neutral captions per evaluation scene after all seeds for the current caption are measured and rejected (default 4). Each replacement keeps the split and framing, and must pass the same effect, drawing quality and integrity checks. Saved prompts, renders and measured readings are reused on resume. |
| `ANIMA_REGIME_UPDATES` | Positive training budget. Defaults to 448. A continuation can extend the budget within the optimizer horizon frozen at the start. |
| `ANIMA_REGIME_HORIZON` | Initial optimizer horizon, at least the requested budget. Defaults to 1024. |
| `ANIMA_REGIME_G_LR`, `ANIMA_REGIME_D_LR`, `ANIMA_REGIME_PARTICLE_LR` | Starting rates for the generator, critic and particle table. Known phrases can use their recorded recipe. |
| `ANIMA_REGIME_ALPHA_SEARCH=0` | Export at the starting gain without post-fit search. |
| `ANIMA_EXPORT_POLICY` | Fresh training defaults to `paired-up-v2`. Set `raw` for a fresh uncalibrated control. |
| `ANIMA_REGIME_MEASURE=1` | Also measure the eight ranking scenes during post-fit qualification. |
| `ANIMA_REGIME_CURVE=112,224` | Measure retained checkpoints of a finished run, each with its own alpha search. Scaled results go in `curve/guided/`. |

On continuation, the trainer can remeasure legacy teacher images under the current questions. Older foreground-masked targets and optimizer checkpoints stay available for historical replay. A new fit on those scenes uses the whole-frame targets.

## Directional selection

A Studio writer can reserve a new grid with `edit_policy=paired-direction-v1`.
For general edits, the writer describes a starting state with room for
the change. A removal starts with the object visible. On both images the
judge scores how closely the target matches the requested end state.
A higher score means **less** of the property for a reduction.

The ordinary Off ceiling is 0.35. A graded change can start as high as
0.50 when the judge gives at least 0.75 for room to change. A treatment
needs an On score of at least 0.75, a gain of at least 0.35 and a paired
direction score of at least 0.75. Both images must pass structural checks.
Match and quality must each reach 0.50. The trainer ranks the survivors
by gain times quality times direction, with scene match and then On score
breaking ties. A requested zoom can change the view. A zoom alone cannot
stand in for more detail on a coat.

The additional questions share existing readings. Unanswered comparisons
pause for a retry with the same inputs. A measured empty batch gets a
bounded rewrite at the original thresholds. Another empty batch or the
overall scene limit stops collection before fitting. The native search
and confirmation keep the directional check. The settings are frozen
with the scene and teacher receipts. A successful increase says nothing
about a decrease until that direction has also been tested.

The fixed profiles below keep their separate selection and placement
checks even with a Studio reservation. Older grids and the unmarked
command-line workflow keep the existing rules.

## Fixed teaching requirements

New written runs for **round wire-frame glasses** and **watercolor painting**
save a `teaching_profile` in the prompt writer and selection receipts.
The writer supplies a neutral scene once. Each treatment keeps the full
description and seed and adds just the requested edit. The same rules
for neutral captions apply to held-out scenes and replacement prompts.
Saved runs without a profile keep their existing collection rules.

* **Glasses** require two thin circular metal rims with clear lenses fitted
  over the eyes. The adult subject, head angle, gaze, face size, camera
  position and background must stay in place. Prompts that require a bare
  or unobstructed nose bridge conflict with the edit.
* **Watercolor** requires transparent washes and visible pigment behavior
  across the whole scene. Both images must show the scene directly. A page,
  frame, sketchbook, tint or altered composition fails the pair.

These runs keep the OFF ceiling of 0.35 and a fixed minimum of 0.75 for
ON, quality, scene match and each of eight visual checks. The paired
questions add judge calls for otherwise eligible candidates. Optional
review can only substitute another qualifying pair. Missing measurements
cannot qualify. Resume a paused collection to retry the saved images.

The trainer works in batches of up to eight starts by default. An empty
measured batch calls for simpler scenes and revised edit wording. A second
empty batch stops collection. The total start budget is twice the initial
scene count. When collection falls short, inspect `teacher-rounds.json`
for failed checks and unanswered readings. No incomplete collection is
passed to the fitter.

## Review teachers before training

Install the pinned [Vibe dependencies](../../configs/anima/requirements-vibe.lock)
and set `ANIMA_REGIME_REVIEW_TEACHERS=1` before starting the command above
in a new run directory. This adds judge calls on existing renders. It costs
no extra teacher images. The original admission cutoff, pair count and
collection budget still govern when collection stops.

The judge sees OFF followed by ON. A useful pair clearly adds the requested
effect to a readable scene while preserving the subject and shot. An
alternative needs a paired score of at least 0.75 to replace a teacher
scoring at most 0.25. An alternative can come from the same scene or a
different one and, for ordinary profiles, can fall below the original ON cutoff. It still needs
positive gain, OFF at most 0.35, passing structure and quality and match
of at least 0.5. The final set keeps one pair per scene. Uncertain decisions
leave the original in place. A missing answer pauses review for retry.

`teacher-review-policy.json` records the opt-in. `teacher-rounds.json`
keeps the original admissions. `teacher-review.json` saves the paired
readings and decisions. In `teachers.json`, compare `admitted` with
`kept` to see exactly which examples changed. The gallery and native
target builder use `kept`. Resume in the same directory to finish any
missing readings. Completed reviews replay without new judge calls.

Keep the policy and custom budgets fixed on continuation. Existing
unmarked collections and frozen architecture comparisons cannot opt in.
Resume FULL checkpoints and prepared comparisons with the release that
created them. This option changes teacher selection only. Its effect on
the quality of trained Anima sliders remains unmeasured.

## Calibrated delivery

Turbo and regular Anima use the [same export policy](../../VIBE.md#exportv2-for-fresh-training).
The final checkpoint stays untouched. A separate native teacher under
`calibrated/` supplies both fixed-strength and searched releases. The
selected alpha is constant across all sampler steps. The optional hillclimb
below changes only how the trainer chooses that alpha.

For a new release, `result.json` records the original `training_raw`, the
delivered `raw` and the `export_v2` calibration receipt. The receipt also
travels beside the safetensors. An identity outcome retains the optimizer
weights. Continue reuses the saved policy, delivery and search reservation.
Unmarked historical runs keep their prior behavior.

## Require a clear effect and hillclimb the strength

For a new run, set `ANIMA_REGIME_ALPHA_HILLCLIMB=1` before the trainer command and leave `ANIMA_REGIME_ALPHA_GRID` unset. This switches on the following defaults. Each setting can be overridden separately.

```sh
export ANIMA_REGIME_ALPHA_HILLCLIMB=1
export ANIMA_REGIME_ALPHA_MAXIMUM=3
export ANIMA_REGIME_ALPHA_TOLERANCE=.0078125
export ANIMA_REGIME_ALPHA_MINIMUM_EFFECT=.75
export ANIMA_REGIME_ALPHA_MINIMUM_CLEAR=3
export ANIMA_REGIME_ALPHA_MINIMUM_WORKING=2
```

The search starts at one training unit, checks both directions and covers higher strengths up to the cap. It refines the best measured region to the requested tolerance. A narrow peak between probes can still be missed. The cap and tolerance use the same units as the grid search below.

Three of four scenes must clearly show the requested effect. Each clear ON needs an absolute effect score of at least 0.75, a normalized effect of at least 0.5 relative to OFF, and a scene match of at least 0.5. At least two **of those clear scenes** must also reach Studio quality 0.5. The absolute threshold must exceed the neutral ceiling of 0.35. All OFF and ON structures must pass and all scores must be available. The mean quality-weighted gain must be positive.

For an eligible dose `a`, the search maximizes

```text
useful = clamp((ON - OFF) / (minimum_effect - OFF), 0, 1)
U(a) = mean(useful * quality) / (1 + 0.08 * a)
```

Once a scene clears the requested absolute effect, adding more effect to that scene earns no extra credit. A complete, intact panel below target receives `-3 + clear / scenes + U(a)` to guide the next probe. It cannot win. Incomplete or structurally rejected panels receive no score. The search receipt keeps the ordinary gains in `raw_trials`, clear and working counts, reasons, ordered objective scores and any `best_clear_diagnostic` separately from the selection. An abstention leaves the selected alpha empty and stops export. A diagnostic dose is never published.

The trainer freezes the selected gain before confirmation. The same fractions round up on held-out panels, so 16 confirmation scenes require 12 clear and 8 working among those clear. A failed or unmeasured confirmation stops publication. Ranking stays separate. The hillclimb also tells the drawing reader the requested effect so it can account for deliberate facets in stained glass and other intentional textures. The trainer checks `drawing-reader-identity.json` before reusing teachers or OFF readings. Use a fresh directory for a different policy or drawing rubric.

Direct callers can pass `hillclimb=True` to `regime.search` with the same optional keyword arguments and construct `DrawingReader(..., intended_effect=vibe)`. To evaluate the same objective on a fixed grid, supply `minimum_effect` and `grid` with `hillclimb=False`. For an independent panel, `clarity_panel(rows, result["policy"], panel_size=4)` uses the original search size of four when computing required counts.

## Optional bounded strength search

The default search above is unchanged. For a fresh run, set these variables before the trainer command to select the lowest tested gain that works on at least two search scenes.

```sh
export ANIMA_REGIME_ALPHA_GRID=.125,.25,.375,.5,.625,.75,.875,1
export ANIMA_REGIME_ALPHA_MAXIMUM=1
export ANIMA_REGIME_ALPHA_MINIMUM_WORKING=2
```

Every grid point must be positive and within the cap. Both are multiples of the training unit. The native gain is the selected multiple times `strength_unit` (one on Turbo). Without a grid the search walks adaptively within the cap. A grid measures every distinct point and makes the lowest passing choice reproducible. OFF remains the same zero-gain baseline for every comparison.

With a minimum working count, the quality-weighted mean ON minus OFF effect must be positive and every OFF and ON structure must pass. A working scene uses the existing panel criteria, including quality and normalized effect each at least 0.5. Leaving the minimum unset selects the highest quality-weighted gain on the bounded search, retaining the usual handling of ambiguous ON structure. When no strength is eligible, the bounded trainer saves the search evidence and stops before publishing a fallback. Held-out checks remain separate. Resume or verify using the same settings and run directory. The trainer binds these settings in `alpha-search-policy.json`.

For an analysis using the same RAW, OFF cases and reader, call `regime.search` repeatedly on one root. Light uses the points through 0.75 and requires one working scene. Natural uses all points through 1 and requires two. The third call measures the stock objective on that same full grid.

```python
from regime import search

args = (root, render, pool, reader, step, raw, cases)
grid = [.125, .25, .375, .5, .625, .75, .875, 1.]
light = search(*args, unit=unit, grid=grid[:6], maximum=.75, minimum_working=1)
natural = search(*args, unit=unit, grid=grid, maximum=1., minimum_working=2)
stock = search(*args, unit=unit, grid=grid, maximum=1.)
```

Each policy gets its own decision record under `search/`. The returned `alpha` is a multiple or `None`. The record includes original Studio scores in `raw_trials`, panel counts in `working_counts`, gate outcomes in `reasons` and eligible scores in `trials`. Only requested probes are reused. Set `reader.measurement_identity` to a stable JSON value when changing a custom observer. Changes to the RAW, unit, cases, questions, runtime or recorded provider also separate measurements.

The opt-in settings require a compatible particle-sliders-core version with fixed-grid search, hillclimbing and a minimum eligible score. Studio pins the trainer, bridge and shared core. Adoption requires a reviewed release and pin updates. The ordinary training worker inherits these variables from its process environment. Continue must copy both policy and drawing receipts alongside verification. The separate comparison launcher filters `ANIMA_REGIME_*` and would need to forward the requested settings explicitly.

## Historical character-only runs

The following measurements used the previous costume objective and foreground-masked targets.

## Why 448 updates

One pirate captain run was saved ten times and each checkpoint measured with its own alpha search and the eight ranking characters. [Every reading](../../docs/vibe-regime/pirate-captain-by-updates.json)

| Updates | Alpha it needs | Ranking score | Working | Score at alpha 1.0 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 1.69 | 26.4 | 3 of 8 | 4.7 |
| 256 | 2.0 | 38.0 | 8 of 8 | 0.0 |
| 320 | 1.5 | 30.9 | 6 of 8 | 0.6 |
| 384 | 1.875 | 39.6 | 6 of 8 | 2.9 |
| 448 | 1.94 | 43.8 | 8 of 8 | 21.6 |
| 512 | 1.875 | 39.4 | 8 of 8 | 18.7 |
| 576 | 1.5 | 36.9 | 7 of 8 | 30.5 |
| 640 | 1.125 | 43.2 | 7 of 8 | 33.3 |
| 704 | 1.625 | 41.8 | 6 of 8 | 27.1 |
| 768 | 1.375 | 45.1 | 8 of 8 | 30.0 |

448 is the earliest checkpoint that is good by every reading: all eight characters work, it scores as well as any later one at its own alpha, and it is the first where the hat appears at alpha 1.0. It needs an alpha near 1.9, and at that alpha a waist-up portrait becomes a three-quarter or full-length shot. From 576 on the slider works near alpha 1.1 to 1.5 and keeps the framing. On the card shared during these runs an update took 11 to 15 seconds, so 448 updates is 80 to 115 minutes of training and the fixed work around it is about 14 minutes.

## First run: pirate captain, measured in full at 512 updates

[Result with every reading](../../docs/vibe-regime/pirate-captain.json)

| | |
| --- | --- |
| Teachers kept | 24 of 24, mean worth 76.8 |
| Training | 512 updates, no structural failure |
| Chosen | update 512 at constant alpha 1.875, search score 44.83 |
| Eight ranking characters | 39.42, 8 of 8 working, structural check 8 pass |
| Sixteen held-back scenes | 38.40, 14 of 16 working, structural check 13 pass and 3 unresolved |

The first attempt kept 2 of 24 scenes. Its treatments appended the vibe to the person's ordinary clothes and said the scene was unchanged. The frozen model then drew a second figure in costume beside the person, or a before-and-after sheet. Replacing the clothing in the same sentence fixed it with no other change.

## Training longer lowers the working strength

The same run continued to 768 updates chose update 640 at constant alpha 1.125. [Result](../../docs/vibe-regime/pirate-captain-768.json) · [Each saved checkpoint measured](../../docs/vibe-regime/pirate-captain-by-updates.json)

| | 512 updates | Continued to 768 |
| --- | ---: | ---: |
| Chosen | update 512, alpha 1.875 | update 640, alpha 1.125 |
| Eight ranking characters | 39.42, 8 working | 43.23, 7 working |
| Sixteen held-back scenes | 38.40, 14 working | 36.94, 14 working |
| Same scene, ranking and held-back | 36 and 27 | 48 and 45 |
| Score at alpha 1.0 on the search characters | 18.7 | 33.3 |

The scores are level. What changed is the strength: at 1.125 a waist-up portrait stays a waist-up portrait, where at 1.875 it became a three-quarter or full-length shot. Measured one checkpoint at a time, 256 updates is the first that scores well (38.0 on the ranking characters, at alpha 2.0), and 128 is not enough (26.4).

## What the run shows is still open

- **How many updates a vibe needs for a strength near 1.** For this vibe 640 of 24 scenes was enough. One run does not fix the number.
- **Every character gets nearly the same coat and hat.** The repeat reading is 70 to 76, against 25 to 48 for Final Boss. For a single named costume that sameness is the vibe, so the repeat discount understates this slider. A vibe should say whether it wants variety.
- **One vibe is one test.** The wardrobe clauses and the scene grid are not specific to pirates, but no second phrase has been run.
