# Train a slider from a visual phrase

Run the phrase trainer in the pinned Anima environment, with an empty run directory or the directory of an interrupted run.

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
2. The trainer first renders and qualifies 16 starting images. Each needs intact structure, drawing quality of at least 0.5 and an OFF effect score of at most 0.35. It then renders three treatments for each qualified starting image at the same seed. A teacher needs an ON score of at least 0.75, positive gain, passing structure, drawing quality and scene match of at least 0.5. The trainer ranks admitted treatments by ON score and qualifies replacement starting images for any unfilled slots. After eight measured attempts with zero admissions, it lowers the ON cutoff by five percentage points and rechecks saved scores. `teacher-rounds.json` records the attempts, approved starting images and cutoff changes.
3. For each selected image, the target builder reuses its exact candidate prompt and seed alongside the neutral prompt at that seed. Existing fitted runs resume with their frozen target recipe.
4. Anima fits at the configured learning rates. At update 48 and the quarter checkpoints, it tests 0.75, 1.0 and 1.25 times the starting gain on up to two matched preview scenes. For CFG above one, a guided fit also tests twice the starting gain. A fit with unscaled targets also tests a gain of `1 / CFG`. It shows the strength with the highest measured vibe gain among intact probes. If the judge cannot measure a result, the preview reports the missing measurement. A run with unscaled targets and CFG above one prefers the lower `1 / CFG` probe in that case. Studio offers a Cancel action during training.
5. The trainer searches for one constant strength after the final RAW is saved. It selects the highest measured mean ON-minus-OFF effect across four search scenes with intact images. Weak effects can still be measured and ranked.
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
| `ANIMA_REGIME_TEACHER_ROUNDS` | Optional cap for fixed-budget comparisons with a pinned teacher score. |
| `ANIMA_REGIME_BASELINE_SEEDS` | Maximum deterministic OFF seeds per evaluation prompt (default 4). Selection uses only OFF images. |
| `ANIMA_REGIME_BASELINE_REWRITES` | Maximum new neutral captions per evaluation scene after all seeds for the current caption are measured and rejected (default 4). Each replacement keeps the split and framing, and must pass the same effect, drawing quality and integrity checks. Saved prompts, renders and measured readings are reused on resume. |
| `ANIMA_REGIME_UPDATES` | Positive training budget. Defaults to 448. A continuation can extend the budget within the optimizer horizon frozen at the start. |
| `ANIMA_REGIME_HORIZON` | Initial optimizer horizon, at least the requested budget. Defaults to 1024. |
| `ANIMA_REGIME_G_LR`, `ANIMA_REGIME_D_LR`, `ANIMA_REGIME_PARTICLE_LR` | Starting rates for the generator, critic and particle table. Known phrases can use their recorded recipe. |
| `ANIMA_REGIME_ALPHA_SEARCH=0` | Export at the starting gain without post-fit search. |
| `ANIMA_REGIME_MEASURE=1` | Also measure the eight ranking scenes during post-fit qualification. |
| `ANIMA_REGIME_CURVE=112,224` | Measure retained checkpoints of a finished run, each with its own alpha search. Scaled results go in `curve/guided/`. |

On continuation, the trainer can remeasure legacy teacher images under the current questions. Older foreground-masked targets and optimizer checkpoints stay available for historical replay. A new fit on those scenes uses the whole-frame targets.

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
