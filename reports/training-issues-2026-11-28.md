# Anima `--vibe` Fine-Tuning Audit: Sabotage, Regressions, and Mistakes

- **Date:** 2026-11-28
- **Repository:** `anima-particle-sliders`
- **Audited commit:** `daab8bb` (`main`)
- **Scope:**
  - 6-stage live training pipeline (`Prepare scenes → Select pairs → Build targets → Fit weights → Tune strength → Verify`) in [`research/vibe-regime/`](../research/vibe-regime/)
  - Unattended study trainer (`anima-vibe-train`) in [`lumen_studio/study/`](../lumen_studio/study/)
  - Opt-in vibe collector (`anima-vibe`) in [`lumen_studio/vibe.py`](../lumen_studio/vibe.py) and [`lumen_studio/vibe_cli.py`](../lumen_studio/vibe_cli.py)

---

## Executive Summary

The live training pipeline ([`research/vibe-regime/regime.py`](../research/vibe-regime/regime.py)) was originally built for **Final Boss / character-costume** vibes (commits `de2cddb`–`bfb8227`). Subsequent language-model PRs (PRs #39–#43, commits `d9fdc61`–`3291263`) attempted to generalize it to arbitrary visual phrases (e.g. `"Soft evening light"`, `"glass marbles everywhere"`, `"forked tail"`) and inject an external run-scoped provider.

Because only isolated pieces were updated while character-costume assumptions remained hardcoded downstream—and because PR #40 stripped safety/quality gates from teacher selection—fine-tuning Anima on lighting, atmosphere, color, or whole-scene vibes like **`Soft evening light`** is actively undermined at nearly every stage:

| Severity | Stage / Area | Root Cause | Impact |
| --- | --- | --- | --- |
| **Critical** | Stage 5–6 (`Tune strength` / `Verify`) | `RECOLOR_QUESTIONS` + `(1 - recolored)` multiplier in `score_case` | **Directly punishes lighting/color/scene vibes for working**; drives alpha search toward the weakest/non-working strength |
| **Critical** | Stage 3 (`Build targets`) | Hardcoded Final Boss U²-Net foreground mask (`0.45` background weight + L2 norm dump) & `late-cues-v1` | Suppresses background lighting (`0.45×`), over-amplifies foreground character (`~1.66×`), rejects non-character scenes, and applies `explicit` only in late detail steps 7–9 |
| **Critical** | Stage 2 (`Select pairs`) | PR #40 (`c4a8f79`) stripped all integrity, quality, pair, and gain checks from `select_teachers` | Trains on structurally failed, broken, split-figure, and zero/negative-gain pairs (`boss >= 0.35` only) while still paying for ~1,000+ wasted judge API calls/round; unbounded `while` loop can run forever |
| **High** | Stage 4 (`Fit weights`) | `Unchecked` stub replaced mid-training validation (`bfb8227`) | UI reports *"checking the current weights"* while running a no-op stub that returns `"pass"`; `spec["watched"]` and `out.integrity.calibrate()` are dead/removed; collapsed runs burn all 448 updates |
| **High** | Provider wiring (PR #43) | `DrawingReader.tile()` subscripts `provider.decide(...)["broken_drawing"]` without `None` check, normalization, caching, or retries | Transient `None` from provider crashes the entire run with `TypeError`; zero disk receipt caching or HTTP retry in provider mode |
| **High** | Stage 5–6 (`Tune strength` / Export) | Truncated `GRID` (`[0.75, 2.0]`), incomplete `panel_score` retry, stale `slider/<vibe>.safetensors` on continuation, unsanitized filename | Cannot calibrate `< 0.75` or `> 2.0`; continuing with `ANIMA_REGIME_UPDATES=640` leaves 448-step weights paired with 640-step `use.json` and mismatched SHA256; `/` in vibe name breaks export |
| **High** | `anima-vibe-train` CLI | `calibrate_constant` ignores `status == "pass"` for `MATCHED_GAIN` concepts; `select_checkpoint` picks quarter checkpoints at fixed `alpha = 1.0` | Structurally broken overdrive alphas (`status == "fail"`) can win reservation and fail confirmation; intermediate checkpoints can beat better final checkpoints before alpha tuning |
| **Medium** | Stage 1 (`Prepare scenes`) | `prompt_writer.py` contradicts downstream U²-Net/single-figure assumptions and dropped safety constraints | Dropped adult-only and no-artist/copyright constraints; only writes teaching scenes while `confirmation` keeps hardcoded `PEOPLE` prompts already containing evening/warm light |
| **Medium** | `anima-vibe` free-text CLI | `training_manifest()` fails to deduplicate surviving prompts across rounds | Early survivors are overweighted up to `rounds×`; no `max_neutral_score`, integrity, or pair checks |

---

## Detailed Findings by Pipeline Stage

### 1. Stage 5 & 6 (`Tune strength` / `Verify`): Objective Actively Punishes Lighting & Whole-Scene Vibes

#### 1.1 Inverted Objective via `RECOLOR_QUESTIONS` (`1 - recolored`)
- **Files:**
  - [`lumen_studio/study/working_score.py:198-209`](../lumen_studio/study/working_score.py#L198-L209) (`RECOLOR_STATE`, `RECOLOR_QUESTIONS`)
  - [`lumen_studio/study/working_score.py:233-239`](../lumen_studio/study/working_score.py#L233-L239) (`score_case`)
  - [`research/vibe-regime/regime.py:97-100`](../research/vibe-regime/regime.py#L97-L100) (`measure`)
  - [`research/vibe-regime/regime.py:129-130`](../research/vibe-regime/regime.py#L129-L130) (`working`)
  - [`research/vibe-regime/questions.py:83-86`](../research/vibe-regime/questions.py#L83-L86) (`build`)
- **What happened:** PR #40 (`c4a8f79`, `3c26b4f`) updated only `asked["effect"]` and `asked["rubric"]` to whole-image phrasing (`scene_questions`), leaving `asked["recolor"]` bound to Final Boss's character-only recolor penalty:
  > *"Image 1 is the original illustration. Image 2 is an edit meant to **redesign only the central character**."*
  > *"Compared with image 1, has the edit **recolored the surroundings as well as the character, so that the walls, floor, sky or light took on one new color cast** such as red or purple? Answer near zero when the **surroundings keep the colors and lighting of image 1**."*
- **Math & effect:**
  $$\text{case} = \text{effect}(\text{boss}, \text{original}) \times \text{quality} \times (1 - \text{recolored})$$
  and `working` additionally requires `r["recolored"] < 0.5`.
  - For **`Soft evening light`** (or any lighting, weather, color grading, atmosphere, or whole-frame style vibe), shifting the color cast and lighting of the walls, floor, sky, and surroundings *is the requested edit*.
  - Whenever an alpha is strong enough to actually produce soft evening light, `recolored → 1.0` and `case → 0.0`. Strength tuning is therefore forced to select the **weakest alpha** (`0.75`, the floor of `GRID`) where the lighting barely changes.

#### 1.2 Hardcoded Character-Costume `repeat` Penalty That Explicitly Ignores Lighting
- **Files:**
  - [`research/vibe-regime/questions.py:70-82`](../research/vibe-regime/questions.py#L70-L82)
  - [`lumen_studio/study/design_score.py:71-73`](../lumen_studio/study/design_score.py#L71-L73)
- **What happened:** `asked["repeat"]` was never updated for non-costume vibes. It still asks the judge:
  > *"Compare the central character designs in these two illustrations... How much is the same underlying `{vibe}` design repeated across the characters? Consider the silhouette, body construction, headwear, costume shapes and signature visual idea together... **Differences in setting, lighting, hue, camera or pose alone say little about the design.**"*
- **Effect:** `summarize()` discounts every pair by `repeat * min(left, right) / 2` (up to a 50% penalty). Comparing "headwear and costume shapes" while explicitly ignoring lighting is meaningless for `"Soft evening light"`, and penalizing cross-scene consistency hurts any vibe that should apply a uniform look across scenes (a flaw even [`research/vibe-regime/README.md:92`](../research/vibe-regime/README.md#L92) acknowledged for `"pirate captain"`).

#### 1.3 Single-Human-Character `quality` Gate
- **Files:**
  - [`lumen_studio/study/working_score.py:150-195`](../lumen_studio/study/working_score.py#L150-L195) (`FIGURE_QUESTIONS`, `PAIR_QUESTIONS`)
  - [`lumen_studio/study/working_score.py:212-217`](../lumen_studio/study/working_score.py#L212-L217) (`quality`)
- **What happened:** `quality = min(drawn, one_figure, figure)` requires:
  - `figure`: *"one character whose head and body are both clearly drawn and connected"* (explicitly penalizing *"a tree-like, flame-like or abstract mass with no person"*), and
  - `one_figure`: *"exactly one central character, as image 1 does? Answer near zero when there are two or more figures... or no clear figure at all."*
- **Effect:** Any landscape, interior, object, animal, or multi-person scene is scored `quality ≈ 0.0 → score_case ≈ 0.0`.

#### 1.4 Hardcoded Final Boss Panels, Evening-Lit Confirmation Prompts, and Fabricated OFF Baselines
- **Files:**
  - [`research/vibe-regime/regime.py:289-292`](../research/vibe-regime/regime.py#L289-L292) (`PARENT_STUDY / "cohort-retest/panels.json"`)
  - [`research/vibe-regime/regime.py:85-90`](../research/vibe-regime/regime.py#L85-L90) (`original` fallback)
  - [`research/vibe-regime/library.py:35-49`](../research/vibe-regime/library.py#L35-L49) (`PEOPLE` confirmation rows)
  - [`lumen_studio/study/working_score.py:221-230`](../lumen_studio/study/working_score.py#L221-L230) (`BOSS_FLOOR = 0.25`, `BOSS_ENOUGH = 0.75`)
- **Issues:**
  1. Alpha search (`panel["search"]`) and ranking (`panel["ranking"]`) read hardcoded Final Boss character panels from a machine-specific path (`/ml2/particlesliders-working/anima-pg012-adult-sliders-20261125/cohort-retest/panels.json`).
  2. `spec["confirmation"]` is never rewritten by `prompt_writer.py`; it always uses hardcoded `library.PEOPLE` entries that **already specify evening/warm/soft lighting**: `'in dim evening light'` (`observatory`), `'in golden late light'` (`vineyard`), `'in soft afternoon light'` (`tea-house`), `'in warm lamp light'` (`print-shop`), `'in soft morning light'` (`cafe`), `'in cheerful warm light'` (`toy-store`). Because `ws.effect(boss, original)` returns **`0.0` whenever `original >= 0.75`**, already-lit scenes cannot show positive effect.
  3. In [`regime.py:85`](../research/vibe-regime/regime.py#L85), `original` is computed by passing `(a, a)` (the same image twice) to a comparative prompt (`"Image 1 is the original. How clearly does image 2 show ...?"`).
  4. In [`regime.py:89`](../research/vibe-regime/regime.py#L89), if the OFF judge call fails (`original is None`), it silently substitutes `ws.BOSS_FLOOR` (`0.25`) instead of leaving the case unmeasured—allowing an already-evening-lit OFF image to earn full credit (`effect = 1.0`) when its OFF reading fails.

---

### 2. Stage 3 (`Build targets`): Hardcoded Final Boss Foreground Mask & Late-Cues Recipe

- **Files:**
  - [`research/vibe-regime/regime.py:318-319`](../research/vibe-regime/regime.py#L318-L319)
  - [`lumen_studio/study/boss_targets.py:22-73`](../lumen_studio/study/boss_targets.py#L22-L73) (`edited_target`, `field_context`, `target_field`)
  - [`lumen_studio/study/boss_targets.py:405-557`](../lumen_studio/study/boss_targets.py#L405-L557) (`add_boss_scenes`)
  - [`research/post-training/matte.py:11-31`](../research/post-training/matte.py#L11-L31)
- **What happens to `"Soft evening light"` targets:**
  1. **Mandatory U²-Net foreground segmentation:** `matte.py` (invoked via hardcoded `CV_PYTHON = "/mnt/nvme/ai/conda/anaconda3/bin/python3"` and `~/.u2net/u2net.onnx`) extracts the single largest connected foreground component and rejects any image whose coverage is outside `[0.07, 0.78]`. Scenes without one central isolated figure are rejected or get a random background object masked.
  2. **Background attenuation (`0.45`) + L2 norm restoration:**
     - `weight = 0.45 + 0.55 * matte` (`boss_targets.py:55`) multiplies the velocity residual by `1.0` inside the U²-Net mask and `0.45` outside it.
     - `edited_target()` (`boss_targets.py:31-35`) then rescales `weighted` back to `residual.norm()`.
     - For a uniform scene-wide lighting edit where the foreground covers 20% of the frame, RMS weight is $\sqrt{0.20(1.0^2) + 0.80(0.45^2)} \approx 0.602$, so norm restoration scales the entire field by `~1.66×`. The **person receives `~1.66×` over-amplified edit** while the **sky, walls, and surroundings receive `~0.75×` suppressed edit**—a `2.2×` lighting discontinuity across the U²-Net matte boundary.
  3. **Late-step cue blending (`position >= 7`):** `target_field()` blends 35% of `explicit - neutral` only at denoising positions 7, 8, and 9 (the last three low-sigma fine-detail steps). This was engineered for Final Boss armor ornamentation; global lighting, shadows, and color temperature are formed in early/mid steps (`0..6`), so late-only intensification injects high-frequency color artifacts rather than coherent illumination.

---

### 3. Stage 2 (`Select pairs`): PR #40 Removed All Quality/Integrity/Gain Filters While Keeping Their Full API Cost

- **Files:**
  - [`research/vibe-regime/teacher_selection.py:7-61`](../research/vibe-regime/teacher_selection.py#L7-L61)
  - [`research/vibe-regime/regime.py:134-195`](../research/vibe-regime/regime.py#L134-L195)
  - [`tests/test_regime_teacher_selection.py:23-37`](../tests/test_regime_teacher_selection.py#L23-L37)
- **Commits:** PR #39 (`d9fdc61`, `0b657a3`, `473dba5`) added `FrameIntegrity` gating on both neutral and candidate images; PR #40 (`c4a8f79`) silently bypassed all of it.
- **Concrete bugs:**
  1. **Zero structural, quality, or pair filtering:** `select_teachers()` filters only on `has_vibe_score(o) and o["boss"] >= 0.35` and ranks strictly by `o["boss"]`. It ignores:
     - `baseline_structure` and `candidate_structure` (a candidate with `candidate_structure == "fail"`—collapsed, split panel, torn geometry—is explicitly accepted, and even locked in by `test_regime_teacher_selection.py:26`),
     - `broken`, `off_broken`, `one_figure`, `figure`, `same_person`, `same_scene`, `quality`, `case`, and `separate` (removed).
     - A broken or duplicated-figure render scoring `boss = 0.82` beats a clean render scoring `boss = 0.80`.
  2. **Zero neutral ceiling and zero gain check:** `select_teachers()` never checks `o["original"]` or `o["boss"] > o["original"]`. A pair whose neutral image already has `original = 0.90` and whose positive scores `boss = 0.85` (negative gain) is selected near the top.
  3. **Weak admission threshold:** `MIN_VIBE_SCORE = 0.35` sits between `"0.25 for ambiguous"` and `"0.50 for weak or partial"` in [`questions.py:58`](../research/vibe-regime/questions.py#L58), admitting weak/ambiguous teachers (compared to `0.75` and `neutral <= 0.35` in [`VIBE.md`](../VIBE.md#L58-L60)).
  4. **Massive wasted judge calls:** `collect()` still submits `integrity(neutral)`, `integrity(image)`, and full `measure(neutral, image)` (including 4× tile `DrawingReader` on both OFF and ON, fired **3× in parallel** for the exact same neutral across each scene's 3 options) — ~14–16 API calls per option (>1,000 API calls per round of 24 scenes × 3 options) — and discards every metric except `boss`.
  5. **Unbounded infinite loop:** [`regime.py:164-192`](../research/vibe-regime/regime.py#L164-L192) loops `while len(kept) < LIMIT:` (`16`) with no maximum attempt cap. Line 189 only raises if *zero* options received *any* finite float in `[0, 1]`. If fewer than 16 scenes can pass both U²-Net masking and `boss >= 0.35` while at least one option returns `0.0` or `0.25`, `collect()` runs forever burning GPU and API quota.

---

### 4. Stage 4 (`Fit weights`): No-Op Mid-Training Checks (`Unchecked`) and Budget/Resume Bugs

- **Files:**
  - [`research/vibe-regime/regime.py:56-60`](../research/vibe-regime/regime.py#L56-L60), [`regime.py:251-258`](../research/vibe-regime/regime.py#L251-L258), [`regime.py:320-321`](../research/vibe-regime/regime.py#L320-L321)
  - [`research/vibe-regime/library.py:63-64`](../research/vibe-regime/library.py#L63-L64)
  - [`lumen_studio/study/training.py:159-168`](../lumen_studio/study/training.py#L159-L168), [`training.py:265`](../lumen_studio/study/training.py#L265), [`training.py:296-297`](../lumen_studio/study/training.py#L296-L297), [`training.py:317-333`](../lumen_studio/study/training.py#L317-L333)
- **Concrete bugs:**
  1. **Fake mid-training weight checks (`Unchecked`):** Commit `bfb8227` replaced real mid-training validation with `Unchecked`, whose `compare()` renders zero images and unconditionally returns `{"status": "pass", "mean_gain": None, "pairs": []}`.
     - At 50% of Stage 4 (update `224` of `448`), the UI reports *"Saving a checkpoint and checking the current weights"*, yet no check occurs.
     - `spec["watched"]` (4 scenes created specifically to detect collapse during training) is never used, and the startup `out.integrity.calibrate()` detector self-test was deleted in `bfb8227`.
     - If GAN training collapses early (as happened at update 48 with `G=0.00075` in [`VIBE.md:363`](../VIBE.md#L363)), training blindly continues through all 448 updates.
     - `train()` still exports and permanently retains intermediate `FULL` + `RAW` checkpoints at steps `112, 224, 336` that Stage 5 never reads.
  2. **Hardcoded single optimizer recipe:** `RATES = {g: 0.00075, d: 0.009, particle: 0.03}`, `UPDATES = 448`, `HORIZON = 1024` are fixed for every vibe, with no rate-search fallback (for comparison, `1990s anime` in [`configs/anima/study-recipes.json:105-110`](../configs/anima/study-recipes.json#L105-L110) required `g=0.000375, d=0.018`).
  3. **Post-training crash if `budget` is not divisible by 4:** In `training.py:159-165`, `cut = budget // 4` and `milestones = range(cut, budget + 1, cut)`. If `ANIMA_REGIME_UPDATES` is not a multiple of 4 (e.g. `450`), `end` is not in `milestones`, so `RAW{end}` and `fit/{end}.json` are never written and `return read(last_result)` at line 333 crashes with `FileNotFoundError` *after* completing all GPU updates.
  4. **Unclamped `HORIZON`:** Setting `ANIMA_REGIME_UPDATES > 1024` passes `total_steps=1024` while running `owner.step < UPDATES` (unlike [`cli.py:142`](../lumen_studio/study/cli.py#L142), which clamps `max(budget, starting_horizon)`).
  5. **Resume crash on shifted milestones:** At [`training.py:296-297`](../lumen_studio/study/training.py#L296-L297), resuming from a cleanly committed step that was not a milestone in the prior run (so `previous` lacks `"raw"`) raises `KeyError: 'raw'` if that step is a milestone under a new budget.

---

### 5. Stage 5 & 6 (`Tune strength` / Export) & PR #43 Provider Bugs

#### 5.1 Provider Injection Bugs (Commits `fef7a70`, `3291263`)
- **Files:**
  - [`lumen_studio/study/working_score.py:96-103`](../lumen_studio/study/working_score.py#L96-L103), [`working_score.py:139`](../lumen_studio/study/working_score.py#L139)
  - [`lumen_studio/study/judge.py:10-20`](../lumen_studio/study/judge.py#L10-L20)
- **Concrete bugs:**
  1. **`TypeError` crash on `None`:** `DrawingReader.tile()` executes `return self.provider.decide("quality", [raw], STATE, QUESTIONS)["broken_drawing"]`. If `provider.decide(...)` returns `None` on refusal or transient error (which `DrawingReader.broken()` at line 144 expects), it crashes the entire run with `TypeError: 'NoneType' object is not subscriptable`.
  2. **No disk receipt caching and no transient HTTP retries in provider mode:** Both `StudyJudge._decide()` and `DrawingReader.tile()` return immediately when `self.provider is not None`, bypassing local receipt lookup/persistence and retry backoffs. Resumes, shared OFF images across 3 treatments and 10 alpha trials, and `panel_score` retries all re-invoke `provider.decide(...)`.
  3. **Skipped score normalization/range validation in `DrawingReader.tile()`:** Non-provider mode normalizes the 5-level score (`0..4`) by dividing by `4` (`working_score.py:139`). Provider mode trusts the raw value returned under `"broken_drawing"` without validating `[0, 1]`.

#### 5.2 Alpha Search & Export Bugs
- **Files:**
  - [`research/vibe-regime/regime.py:62`](../research/vibe-regime/regime.py#L62), [`regime.py:110-131`](../research/vibe-regime/regime.py#L110-L131), [`regime.py:218-248`](../research/vibe-regime/regime.py#L218-L248), [`regime.py:331-356`](../research/vibe-regime/regime.py#L331-L356)
- **Concrete bugs:**
  1. **Hard alpha floor `0.75` and hard ceiling `2.0`:** `GRID = [0.75, 1.0, 1.25, 1.5, 1.75, 2.0]` never probes below `0.75` and never extends a rising edge above `2.0` (contradicting [`VIBE.md:16`](../VIBE.md#L16) and [`scalar_search.py:42-57`](../lumen_studio/study/scalar_search.py#L42-L57)).
  2. **Broken `panel_score()` retry condition:** Line 116 breaks out of the 4-iteration retry loop as soon as `all(r["case"] is not None for r in rows.values())`, even when refused `repeat` pairs leave `score = None`.
  3. **No pass gate on zero-score or failed-integrity sliders:** If every alpha scores `0.0` (or `MEASURE=1` flags every confirmation image with `integrity == "fail"`), `regime.py` still writes `slider/use.json`, `result.json`, and exits `0`.
  4. **Corrupted slider export on continuation (`ANIMA_REGIME_UPDATES`):** Lines 345–348 guard copying the `.safetensors`, `.engine.json`, and `.scoped.json` files with `if not (slider / (name + suffix)).exists():`. Continuing a finished 448-update run to 640 updates **leaves the old 448-step `.safetensors` and sidecars on disk**, yet lines 349 and 355–356 **overwrite `slider/samples.jpg` and `slider/use.json`** with step 640's `alpha`, `updates: 640`, and new `raw_sha256`—creating a broken, hash-mismatched export.
  5. **Unsanitized output filename:** `name = vibe.replace(" ", "-")` (line 344) does not strip `/` or `..`; phrases like `"80s/90s anime"` fail with `FileNotFoundError` or write outside `slider/`.

---

### 6. Stage 1 (`Prepare scenes`): Prompt Writer Misalignment & Dropped Constraints

- **Files:**
  - [`research/vibe-regime/prompt_writer.py:16-36`](../research/vibe-regime/prompt_writer.py#L16-L36), [`prompt_writer.py:40-63`](../research/vibe-regime/prompt_writer.py#L40-L63), [`prompt_writer.py:95-106`](../research/vibe-regime/prompt_writer.py#L95-L106), [`prompt_writer.py:156`](../research/vibe-regime/prompt_writer.py#L156)
- **Issues:**
  1. **Contradicts downstream stages:** `BRIEF` invites freeform whole-scene / composition ideas without mentioning that downstream stages require a U²-Net-segmentable single foreground subject (`matte.py`, `one_figure`, `figure`) and punish background recoloring (`RECOLOR_QUESTIONS`).
  2. **Dropped safety & provenance constraints:** Unlike [`VIBE.md:305`](../VIBE.md#L305) / [`configs/anima/adult-study.json`](../configs/anima/adult-study.json) and [`lumen_studio/vibe.py:32`](../lumen_studio/vibe.py#L32), `BRIEF` omits both the **adult-only subjects** requirement and the **no named artists / copyrighted characters** prohibition—especially risky when explicitly instructing the model to use lowercase Danbooru tags.
  3. **Portrait-only anchors:** `anchors` always sends the 24 hardcoded `PEOPLE` location IDs paired with 100% character framings (`half-body`, `waist-up`, `full-length`, `chest-up`, `seated`; 3 in 5 portraits).
  4. **Fragile provider parsing/retry:** `request_batch` runs bare `json.loads(content)` (no stripping of markdown JSON fences if a provider ignores `response_format`), and `generate_batch` only retries `HTTPError`/`URLError`/`TimeoutError`/`ValueError`, failing immediately on custom provider transport exceptions.

---

### 7. Companion `--vibe` CLI Bugs (`anima-vibe-train` and `anima-vibe`)

#### 7.1 `anima-vibe-train` Ignores Structural Integrity During Alpha Calibration
- **Files:**
  - [`lumen_studio/study/training.py:531-537`](../lumen_studio/study/training.py#L531-L537) (`calibrate_constant`)
  - [`lumen_studio/study/outputs.py:193-213`](../lumen_studio/study/outputs.py#L193-L213) (`Outputs.compare`)
  - [`lumen_studio/study/objectives.py:33-41`](../lumen_studio/study/objectives.py#L33-L41) (`selection_score`)
  - [`lumen_studio/study/cli.py:531-535`](../lumen_studio/study/cli.py#L531-L535)
- **Bug:** For `MATCHED_GAIN` concepts (`1990s anime`, `Visually appealing character`), `Outputs.compare()` still populates `mean_gain` when `status == "fail"` (structural failure). `calibrate_constant()` passes `lambda a: selection_score(evaluate(a), objective)` straight to `search_constant()` without gating on `status == "pass"`. A structurally broken overdrive alpha (up to `5.0`) with high `mean_gain` can win calibration, get permanently reserved in `strengths-reservation.json` and `confirmation-selection.json`, and then cause confirmation to fail with exit code `2`—even when intact lower alphas (`status == "pass"`) were available.

#### 7.2 `anima-vibe-train` on `main` Selects Intermediate Checkpoints at Uncalibrated `alpha = 1.0`
- **Files:**
  - [`lumen_studio/study/training.py:398-420`](../lumen_studio/study/training.py#L398-L420) (`select_checkpoint`)
  - [`lumen_studio/study/cli.py:247`](../lumen_studio/study/cli.py#L247)
- **Bug:** `select_checkpoint()` compares quarter checkpoints at fixed `alpha = 1.0` before alpha calibration, discarding better final checkpoints whose working alpha differs from `1.0` (an unmerged fix exists in `worktrees/fix/final-raw-before-alpha`, commit `2cbece1`). Also note `anima-vibe-train --vibe` only accepts the 3 hardcoded concepts in `adult-study.json` ([`cli.py:314-316`](../lumen_studio/study/cli.py#L314-L316)).

#### 7.3 Free-Text `anima-vibe` Duplicates Surviving Prompts Across Rounds and Lacks Quality Gates
- **Files:**
  - [`lumen_studio/vibe.py:90-127`](../lumen_studio/vibe.py#L90-L127) (`training_manifest`)
- **Bug:** `training_manifest()` iterates over every round in `collection["rounds"]` and hashes `round` into each row ID without deduplicating surviving prompts across rounds. A prompt surviving 4 rounds is emitted 4 times (overweighting early survivors up to `rounds×`). Free-text collection also defaults `max_neutral_score` to `1.0` and performs no `FrameIntegrity` or pair checks.

---

## Recommended Remediation Priority

1. **Separate character-scoped vs. scene/lighting/style vibes (or replace the Final Boss-only scoring & masking):**
   - Stop applying `1 - recolored` and `0.45` U²-Net background masking to lighting, atmosphere, color, and whole-frame vibes (like `"Soft evening light"`).
   - Remove the character-costume `repeat` discount and single-human-figure `quality` requirement for non-character vibes (keep tile drawing quality + whole-frame `FrameIntegrity`).
   - Stop using hardcoded Final Boss `panels.json` and hardcoded evening-lit `PEOPLE` prompts for evaluation; generate vibe-clean evaluation scenes whose OFF images do not already contain the target vibe.
   - Apply full-trajectory / early-to-mid cues for global lighting/style targets instead of Final Boss's `position >= 7` late-cues blend.
2. **Fix Stage 2 teacher selection (`teacher_selection.py` & `regime.py:collect`):**
   - Restore `baseline_structure == "pass"`, `candidate_structure == "pass"`, drawing-quality checks, a neutral ceiling, and positive gain (`boss > original`) filtering.
   - Stop running and paying for unused judge metrics and stop running 3 redundant parallel neutral evaluations per scene.
   - Add a finite maximum round/attempt cap to `collect()` so it terminates cleanly instead of looping forever.
3. **Fix Stage 4 training checks & edge cases (`regime.py`, `training.py`):**
   - Replace `Unchecked` with actual periodic structural/collapse checks on `watched` scenes (or update UI progress reporting truthfully and stop retaining unused intermediate `FULL`/`RAW` checkpoints).
   - Guard `budget % 4 == 0`, clamp `schedule_horizon >= budget`, and handle resuming onto a newly aligned milestone without `KeyError: 'raw'`.
4. **Fix PR #43 provider integration & Stage 5–6 export (`working_score.py`, `judge.py`, `regime.py`):**
   - Guard `None` returns and validate/normalize `[0, 1]` scores in `DrawingReader.tile()` in provider mode; restore receipt caching and transient retries.
   - Expand alpha search below `0.75` and above `2.0`, fix `panel_score()` to retry refused pairs, gate zero-score / failed-integrity sliders, overwrite `slider/<vibe>.*` atomically on continuation, and sanitize `vibe` for filenames.
5. **Fix `anima-vibe-train` & `anima-vibe`:**
   - Filter out `status != "pass"` during `calibrate_constant()` in `lumen_studio/study/training.py`, merge the final-checkpoint-before-alpha fix (`2cbece1`), and deduplicate surviving prompts across rounds in `lumen_studio/vibe.py`.
