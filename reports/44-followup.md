# Follow-Up Audit on PR #45 (Addressing #44)

- **Date:** 2026-11-29
- **Baseline report:** [`reports/training-issues-2026-11-28.md`](./training-issues-2026-11-28.md) (PR #44, `90aaa6f`)
- **Reviewed merge:** PR #45 (`43c1dd5`, `Fix scene-wide vibe training, verification and continuation`)

The follow-up fixes have merged. The production GPU run tested seven optimizer settings and stopped at the watched-scene integrity check. [Production verification and checkpoint images](#production-verification)

---

## Summary

PR #45 substantially addresses every Critical, High, and Medium finding in #44 (and incorporates #42's final-checkpoint selection). All major structural flaws—`RECOLOR_QUESTIONS` / `1 - recolored`, character-only `repeat` and `figure`/`one_figure` gates, mandatory U²-Net foreground masking and late-only `position >= 7` targets, stripped teacher selection filters and unbounded `collect()` loops, the no-op `Unchecked` mid-training stub, provider `None` crashes and missing caches, truncated `[0.75, 2.0]` alpha grid, non-atomic continuation exports, prompt-writer alignment/safety rules, `anima-vibe-train` broken-alpha calibration, and `anima-vibe` cross-round duplication—are resolved.

Reviewing the merged diff against #44 surfaces **four concrete follow-up bugs/gaps**, a handful of **minor residual issues**, and the remaining need for a **full-length production GPU verification run**.

---

## Coverage of #44

| #44 Section | Status | Implementation in PR #45 |
| --- | --- | --- |
| **1. Stage 5–6 (`RECOLOR`, `repeat`, `figure`/`one_figure`, Final Boss panels, `(a, a)` OFF, `BOSS_FLOOR`)** | Fixed | [`scene_questions.py:66-77`](../lumen_studio/study/scene_questions.py#L66-L77) removes `recolor`, `repeat`, and `figure` for `WRITER_VERSION`, using a single-image `effect` question and a scene-aware `pair.matched` question that allows lighting/color/style edits. [`scene_score.py:24-68`](../research/vibe-regime/scene_score.py#L24-L68) evaluates OFF as a single image, never substitutes `BOSS_FLOOR`, and builds vibe-clean (`<= 0.35`) OFF baselines from newly authored panels rather than Final Boss `panels.json` or evening-lit `PEOPLE`. |
| **2. Stage 3 (U²-Net matte, `0.45` background weight + L2 norm dump, `position >= 7` late cues)** | Fixed | [`boss_targets.py:52-81`](../lumen_studio/study/boss_targets.py#L52-L81) adds `whole-scene-all-cues-v1` (`whole_scene=True` in [`regime.py:244-246`](../research/vibe-regime/regime.py#L244-L246)): no U²-Net mask or norm restoration, blending `positive.lerp(cue, 0.35)` uniformly across the full frame at all 10 positions. Legacy target caches remain isolated and are exposed via [`expose_targets()`](../research/vibe-regime/slider_export.py#L23-L37) only after confirmation passes. |
| **3. Stage 2 (stripped filters, `0.35` threshold, wasted/3× neutral calls, unbounded loop)** | Fixed | [`teacher_selection.py:3-18`](../research/vibe-regime/teacher_selection.py#L3-L18) enforces `baseline_structure == candidate_structure == "pass"`, `original <= 0.35`, `boss >= 0.75`, `boss > original`, `quality >= 0.5`, and `matched >= 0.5`. [`regime.py:48-107`](../research/vibe-regime/regime.py#L48-L107) reads each neutral once, short-circuits all 3 treatments on neutral rejection, and enforces a persistent round limit (`ANIMA_REGIME_TEACHER_ROUNDS`, default `8`). |
| **4. Stage 4 (`Unchecked` stub, dead `watched`/`calibrate`, fixed rates, `budget % 4`, `HORIZON`, shifted-milestone `KeyError`)** | Fixed | [`regime.py:177-199`](../research/vibe-regime/regime.py#L177-L199), [`229-235`](../research/vibe-regime/regime.py#L229-L235) restores startup `FrameIntegrity.calibrate()`, real `watched` checks at `min(48, updates)` and quarters via `WatchedOutputs`, recipe/env rate loading, and `rate_candidates` fallback on collapse. [`training.py:160-167`](../lumen_studio/study/training.py#L160-L167), [`266`](../lumen_studio/study/training.py#L266), [`291-300`](../lumen_studio/study/training.py#L291-L300) fixes odd/small budgets, clamped `total_steps`, and shifted-milestone resumes. |
| **5.1 PR #43 provider bugs (`None` crash, caching/retries, validation)** | Mostly fixed | [`judge.py:19-55`](../lumen_studio/study/judge.py#L19-L55) and [`working_score.py:102-105`](../lumen_studio/study/working_score.py#L102-L105) guard `None`, lock and cache successful decisions on disk, retry transient `OSError`/HTTP errors and `None`, normalize `answers` via `_response_values`, and validate `[0, 1]` bounds. *(See Follow-Up #3.)* |
| **5.2 Alpha search & export (`[0.75, 2.0]` grid, retry condition, pass gate, continuation export, filename)** | Mostly fixed | [`regime.py:131-160`](../research/vibe-regime/regime.py#L131-L160), [`270-280`](../research/vibe-regime/regime.py#L270-L280) uses adaptive `search_constant` (`1/32` to `5.0`) and gates publication on confirmation passing. [`slider_export.py:40-78`](../research/vibe-regime/slider_export.py#L40-L78) verifies weight hashes and sidecar steps, sanitizes filenames (also in [`guard.py:39`](../research/post-training/guard.py#L39)), and atomically exchanges `slider/` with a symlinked `result.json`. *(See Follow-Ups #1 and #4.)* |
| **6. Stage 1 (prompt writer alignment, safety/provenance, anchors, JSON parsing/retry)** | Fixed | [`scene_prompts.py:17-78`](../lumen_studio/study/scene_prompts.py#L17-L78) restores adult-humans-only and no-named-artists/copyrighted-characters rules, allows non-human/scene subjects across generic framings ([`scene_library.py:81-92`](../lumen_studio/study/scene_library.py#L81-L92)), authors all 5 splits, strips markdown JSON fences, and wraps custom `provider.chat()` exceptions for retry. |
| **7. Companion CLIs (`anima-vibe-train`, `anima-vibe`)** | Fixed | [`training.py:401-415`](../lumen_studio/study/training.py#L401-L415), [`504-584`](../lumen_studio/study/training.py#L504-L584) requires the final budgeted RAW and filters `status != "pass"` during calibration and replay (including screened rate-panel checks inside `evaluate`). [`cli.py:310-327`](../lumen_studio/study/cli.py#L310-L327) authors free-text specs with `scene=True` integrity and `0.35` neutral ceiling. [`vibe.py:90-177`](../lumen_studio/vibe.py#L90-L177) deduplicates surviving prompt pairs across rounds, defaults `--max-neutral-score` to `0.35`, and gates on paired integrity + match checks. |

---

## Remaining Issues to Follow Up On

### 1. [Medium] Transient `unmeasured` probe in `regime.py:search()` silently freezes `selection.json`
- **File:** [`research/vibe-regime/regime.py:143-160`](../research/vibe-regime/regime.py#L143-L160)
- **What happens:**
  ```python
  def trial(alpha):
      path = folder / (float(alpha).hex() + ".json")
      if path.exists():
          doc = read(path)
      else:
          doc = reader.panel(pool, cases, render(cases, alpha))
          if doc["status"] != "unmeasured":
              atomic_json(path, dict(alpha=alpha, **doc))
      return doc["score"] if doc["status"] == "pass" else None
  ```
  `trial()` deliberately avoids caching `path` when `doc["status"] == "unmeasured"`, anticipating a retry on resume—but still returns `None` (identical to `"fail"`) instead of raising `Unmeasured`.
- **Impact:** If a transient judge outage hits one alpha probe (e.g. `1.25`) while another probe (e.g. `1.0`) succeeds, `search_constant` completes normally and writes `selection.json` permanently recording `[1.25, None]`. That probe is never retried on resume.
- **Suggested fix:** Raise `Unmeasured` immediately inside `trial()` when `doc["status"] == "unmeasured"` (consistent with `WatchedOutputs.compare()`), so resuming re-runs only the unmeasured alpha while reusing already-cached `*.json` probes.

### 2. [Medium] Resuming `collect()` during an ongoing judge outage burns teacher-round budget
- **File:** [`research/vibe-regime/regime.py:78-103`](../research/vibe-regime/regime.py#L78-L103)
- **What happens:** On resume after an unmeasured round (`Unmeasured` raised at line 101), line 83 re-measures rows that contain `reading_status == "unmeasured"` (and line 81 re-measures all legacy rows). However, `collect()` neither saves updated `progress` nor checks whether those re-measured rows are still all `unmeasured` before entering `while len(result["kept"]) < LIMIT and attempt < attempts:` at line 86.
- **Impact:** If the judge is still unavailable on resume, `collect()` immediately renders a brand-new round of images, advances `attempt`, writes another all-unmeasured round to `teacher-rounds.json`, and burns through the `ANIMA_REGIME_TEACHER_ROUNDS` cap across retries.
- **Suggested fix:** Check whether the re-measured prior rows are still all `unmeasured` (raising `Unmeasured` before entering the `while` loop), and persist `progress` after re-measuring prior rows when any reading changed.

### 3. [Medium] `provider_decision()` does not retry custom non-`OSError` transport exceptions
- **File:** [`lumen_studio/study/judge.py:34-39`](../lumen_studio/study/judge.py#L34-L39)
- **What happens:** Unlike [`scene_prompts.py:51-57`](../lumen_studio/study/scene_prompts.py#L51-L57)—which wraps any non-`HTTPError` exception from `provider.chat()` in `OSError` so transient provider SDK errors are retried—`provider_decision()` only catches `OSError` from `provider.decide()`.
- **Impact:** An injected provider using `httpx` (whose transport exceptions do not subclass `OSError`) or raising a custom transient error fails immediately without hitting the retry loop.
- **Suggested fix:** Align `provider_decision()` with `scene_prompts.py`: treat explicit non-retryable HTTP `4xx` errors (other than `408`/`429`) as fatal, and retry other transient provider exceptions (or document/define an explicit transient exception contract on the provider interface).

### 4. [Medium] Confirmation pass gate accepts 1 working scene out of 16
- **File:** [`research/vibe-regime/scene_score.py:80-83`](../research/vibe-regime/scene_score.py#L80-L83)
- **What happens:**
  ```python
  working = sum(row["case"] is not None and row["case"] > 0 and row["quality"] >= MIN_QUALITY
                and ws.effect(row["boss"], row["original"]) >= .5 for row in rows.values())
  status = ("fail" if any(row["candidate_structure"] == "fail" for row in rows.values())
            else "unmeasured" if score is None else "pass" if working else "fail")
  ```
- **Impact:** This correctly blocks zero-score and failed-integrity sliders, but `if working` means a slider passes confirmation and gets published if **1 of 16** held-out confirmation scenes works (e.g. `score ≈ 0.015`) while the other 15 show zero effect.
- **Suggested fix:** Consider requiring a minimum working fraction/count on confirmation (e.g., `working >= max(1, len(rows) // 2)` or a minimum panel score) rather than `working >= 1`, keeping search permissive (`working >= 1`) so alpha bracketing still works on weak early checkpoints.

---

## Minor Residual Notes

1. **Mixed question types in Stage 4 `watched` `mean_gain` logs** ([`regime.py:178-179`](../research/vibe-regime/regime.py#L178-L179), [`outputs.py:133-137`](../lumen_studio/study/outputs.py#L133-L137)): `fit()` populates `watched` OFF baselines from `asked["effect"]` (`noul`), while `Outputs.score()` scores ON with `asked["rubric"]` (4-level `score`). This does not affect pass/fail gating (which only checks `status`), only the diagnostic `mean_gain` logged in `fit/{step}.json`.
2. **Residual single-character wording in `FrameIntegrity(..., scene=True)`** ([`vibe_integrity.py:16-46`](../lumen_studio/vibe_integrity.py#L16-L46)): `SCENE_DEFECTS` updates `no_readable_image` for landscapes/objects/groups, while `split_or_duplication` (*"repeat the main character"*) and the ambiguous-band follow-up `STRUCTURE_DETAILS["accidental_geometry"]` (*"ceases to read as a single formed figure"*) retain single-figure wording.
3. **Uncalibrated integrity check in `anima-vibe` free-text CLI** ([`vibe.py:99-119`](../lumen_studio/vibe.py#L99-L119)): `free_text_checker()` uses a single paired `noul` call (`neutral_intact`, `positive_intact`, `matched >= 0.8`) rather than calibrated `FrameIntegrity`. Lightweight and reasonable for `anima-vibe`, just worth keeping in mind if stricter defect parity with `regime.py` / `anima-vibe-train` is desired later.
4. **Filesystem portability of `renameat2(..., RENAME_EXCHANGE)`** ([`slider_export.py:15-20`](../research/vibe-regime/slider_export.py#L15-L20)): Works cleanly on standard local Linux filesystems (ext4/xfs/btrfs), but will raise `OSError` (`EINVAL`/`ENOSYS`) on mounts that do not support `RENAME_EXCHANGE` (e.g. certain NFS/FUSE mounts) or non-Linux hosts.

---

## Verification Gap

- **Full-length GPU run still needed:** PR #45 verified the rewritten pipeline with unit tests (540 checks) plus a bounded 1-scene, 3-update Anima Turbo v1.1 GPU smoke run on `"Soft evening light"`. A full 16-scene, 448-update run with held-out confirmation is still needed to verify that `whole-scene-all-cues-v1` targets (`0.65 * positive + 0.35 * explicit` at all 10 positions) converge cleanly and produce strong lighting/atmosphere sliders on held-out scenes.

## Production verification

**2026-11-30 — Soft evening light.** All seven predefined optimizer settings failed the watched-scene integrity check before the requested 448 updates. The furthest checkpoint was update 224. The run ended before strength selection or held-out ON scoring, and it published no slider. Whether this target recipe produces a strong held-out lighting effect at 448 updates remains an open question.

The follow-up fixes are on main. Unanswered strength probes and teacher readings can be retried against their original inputs. The judge retries temporary SDK failures. Confirmation requires intact, measured outputs and a working effect in at least 8 of the 16 held-out scenes. The same changes aligned the watched scoring scales, generalized the scene-integrity questions, calibrated the free-text CLI and made new slider exports portable. The final code revision passed 571 product tests, 11 metadata tests and one installed-wheel check. [Audit fixes (#46)](https://github.com/HyperGAN/anima-particle-sliders/pull/46) · [Deterministic OFF selection (#48)](https://github.com/HyperGAN/anima-particle-sliders/pull/48) · [Watched-scene verification (#51)](https://github.com/HyperGAN/anima-particle-sliders/pull/51)

### Training inputs

Anima Turbo v1.1 ran at 512 × 512, 10 sampling steps and CFG 1, using ParticleGAN 0.12.0 and shared core `f941883`. The writer froze 24 teaching prompts, 4 watched scenes, 4 strength-search scenes, 8 ranking scenes and 16 confirmation scenes. The teacher budget was extended to 16 rounds and the OFF budget to 32 deterministic seeds per prompt. The qualification thresholds and the frozen prompts stayed fixed.

- By round 12, 16 teachers had qualified from 162 scene/seed combinations and 486 proposed treatments. Their mean neutral effect was 0.2762, mean treatment effect 0.8250 and mean scene match 0.7213.
- The fit used 320 target records, 20 per teacher, with the whole-scene blend of 65% positive and 35% explicit at every denoising position.
- An independent OFF-only preflight qualified all 8 ranking scenes and all 16 confirmation scenes. The longest confirmation search needed 24 seeds. Every accepted OFF image passed integrity and scored at or below 0.35 for the requested lighting effect.

### Watched checkpoints

The fit used a 1,024-update schedule horizon and checked four fixed scenes at slider strength 1.0. Every scene had to retain its structure. The single-image reader passed its three calibration controls. For ambiguous single-image readings, the paired reader passed four controls covering an intact original, a dimmed original, a broken image and a split image. A failed rate retained its checkpoint and readings.

| Setting | Generator LR | Discriminator LR | Particle LR | Passed updates | First failed update | Rejected watched scene IDs |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| 1 | 0.00075 | 0.009 | 0.03 | 48 | 112 | 01 |
| 2 | 0.000375 | 0.009 | 0.03 | — | 48 | 04 |
| 3 | 0.0015 | 0.009 | 0.03 | — | 48 | 04 |
| 4 | 0.00075 | 0.0045 | 0.03 | — | 48 | 01, 02, 03, 04 |
| 5 | 0.00075 | 0.018 | 0.03 | 48, 112 | 224 | 03 |
| 6 | 0.00075 | 0.009 | 0.015 | 48, 112 | 224 | 03 |
| 7 | 0.00075 | 0.009 | 0.06 | 48 | 112 | 03, 04 |

The two settings that reached update 224 both failed on scene 03, the flower-arranging scene. The paired reader scored intact/defect at 0.34/0.70 for setting 5 and 0.31/0.86 for setting 6. The pass thresholds were intact ≥ 0.80 and defect < 0.50. Setting 4 failed on all four scenes at update 48. Its courtyard output shows a repeated tile pattern across the frame.

The contact sheet shows one rejected scene per setting, with the neutral image above its slider output. The JSON records all four scene readings at every observed checkpoint, the calibrated judgments, the frozen prompts and the SHA-256 hashes for the images, weights and target shards. [Checkpoint contact sheet](../docs/vibe-regime/soft-evening-light-checkpoints.jpg) · [Qualification and checkpoint evidence](../docs/vibe-regime/soft-evening-light-qualification.json)
