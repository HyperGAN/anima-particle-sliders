# Memory requirements

| Operation / profile | GPU count | Calculated VRAM per GPU (GiB) | Calculated host RAM (GiB) | Input limits / precision |
|---|---:|---:|---:|---|
| Train 768px default no checkpointing | 1 | 72 | 24 | 768×768; ≤512 tokens; B=2; BF16 frozen; FP32 adapter/critic/activation envelope; no checkpointing |
| Train 768px explicit checkpointing | 1 | 20 | 24 | 768×768; ≤512 tokens; B=2; BF16 frozen; FP32 adapter/critic/activation envelope; checkpointed |
| Train 768px dense fallback | 1 | 204 | 24 | 768×768; ≤512 tokens; B=2; BF16 frozen; FP32 adapter/critic/activation envelope; no checkpointing |
| Render 768px | 1 | 20 | 24 | 768×768; ≤512 tokens; B=1; BF16 frozen; FP32 adapter/critic/activation envelope; no checkpointing |
| Render 1536px | 1 | 44 | 24 | 1536×1536; ≤512 tokens; B=1; BF16 frozen; FP32 adapter/critic/activation envelope; no checkpointing |

These are **calculated planning budgets, not measured peaks or hard runtime ceilings**. GiB means 2³⁰ bytes. They describe the finite profiles above, one worker and one learned slider, with RAW weights and **no model-weight EMA**. A larger image, token sequence, image/reference count, logical batch, cache or number of simultaneous workers needs a new calculation; there is no finite universal maximum for unbounded inputs.

## Scope and residency

Base: **`circlestone-labs/Anima@f973fc41ec7545364ac9776c2440285f43ff2a30`**. TurboRuntime loads transformer, Qwen0.6B encoder, conditioner and VAE together on one GPU. The default constructor has checkpointing=False; checkpointing=True is an explicit supported runtime option. One learned adapter is included; simultaneous additional mixer adapters add their own state and graphs.

The 1536 render is the runtime maximum dimension, with one image and ≤512 encoded tokens. Larger request collections, arbitrary batch sizes or extra adapters are outside these rows. No quantized loader is selected by this package.

The table's efficient-SDPA rows require a flash/efficient implementation. An automatic backend can fall back to dense math; use the dense row where provided, or add the dense term below before planning capacity. A planning row does not change code, precision, optimizer, rates, initialization, checkpoints or qualification.

## Frozen and trainable ledger

- split_files/diffusion_models/anima-turbo-v1.1.safetensors: **4,182,230,656 bytes** (3.895 GiB).
- split_files/text_encoders/qwen_3_06b_base.safetensors: **1,192,135,096 bytes** (1.110 GiB).
- split_files/vae/qwen_image_vae.safetensors: **253,806,246 bytes** (0.236 GiB).

The turbo source DiT file also contains its conditioner. The three exact original file sizes bound all four loaded BF16 components; do not add the Base text_conditioner file a second time. The captured Base Diffusers Cosmos config supplies the matching 28-layer/2048-width topology, not a claim that Base and Turbo weights match.

Trainable allowance: **8,373,153 parameters**. 28 × [8×(4×4096+2×4096+2×3072) + 8×6476] +512 bank +40,737 critic = 8,373,153. FP32 trainable weights and gradients require `4A+4A` bytes. Frozen base parameters have no gradient or optimizer tensor allocation. Routed particle-bank parameters, where present, are counted once; a frozen response cache is not a trainable bank.

The archived `bispf_optimized` recipe uses **DualNorm, momentum 0, direction_blend**; it is not assumed to be Adam. Persistent per-parameter moment tensors are0 in this profile; scalar counters are small. The peak ledger additionally reserves **`48A+32MiB` bytes** for protected normals, displacement/direction copies, FP64 promotion and thin-matrix SVD/Gram workspace. This is a conservative temporary-allocation allowance, not a claim that the optimizer uses no memory. Selecting historical `bispf`/Adam instead adds its actual state (typically another`8A` bytes for two FP32 moments); nonzero momentum or a different solver requires recalculation. Weight EMA adds0 bytes and must stay disabled.

## Numeric peak ledger (GiB before headroom)

| Profile | Frozen GPU weights | Activation / decode | Trainable + optimizer | Other GPU allowance | Host loading/cache subtotal |
|---|---:|---:|---:|---:|---:|
| Train 768px default no checkpointing | 5.242 | 48.125 | 0.468 | 0.125 | 15.378 |
| Train 768px explicit checkpointing | 5.242 | 8.250 | 0.468 | 0.125 | 15.378 |
| Train 768px dense fallback | 5.242 | 154.000 | 0.468 | 0.125 | 15.378 |
| Render 768px | 5.242 | 6.750 | 0.031 | 0.125 | 15.378 |
| Render 1536px | 5.242 | 27.000 | 0.031 | 0.125 | 15.378 |

CPU rows place their active tensors in host RAM; their frozen/activation entries are not GPU residency. Sequential phase sub-ledgers are in the source-facts report.

Cache bound for the training profile: **128 rows**, each with three FP32 native fields, plus **256 cached prompts**. Tensor-only cache allowance: `226,492,416+268,435,456` bytes; masks/indices and serialization overhead remain covered by the explicit host subtotal and reserve. These bounds are inputs to this calculation, not new runtime limits.

## Activation, cache and host calculation

The auditable inputs and per-profile subtotals are in [source-facts.json](https://github.com/HyperGAN/anima-particle-sliders/blob/791a80a4f38a9b8cb096d719b6758a79325bd7d2/docs/memory/source-facts.json). For a transformer envelope, let `N=image tokens+bounded text tokens`, `D=hidden width`, `I=FFN width`, `H=attention heads`, `L=covered blocks`, and `B=simultaneously retained native graphs`:

- One-block inference allowance: `4B(16ND+6NI)` bytes. The4-byte coefficient deliberately covers FP32 intermediates even for BF16 weights;16 and6 allow Q/K/V/output, normalization/residual, gated FFN and adapter intermediates.
- Uncheckpointed training allowance: `4LB(16ND+6NI)`; checkpointed allowance: `4(4LBND+2B(16ND+6NI))`. Checkpointing saves layer inputs and recomputes block internals; it does not remove the frozen model, adapter or critic.
- Dense math fallback adds `8BH N²` bytes for inference and `16LBH N²` for uncheckpointed training, or `32BH N²` for the checkpointed current-block envelope. These are conservative materialized-score/probability allowances; flash/efficient SDPA avoids that quadratic storage. GQA expansion uses the query-head count for this bound.
- Decode allowance is separately based on bounded output/tile area and channel width; profile notes record the bound. Peak is the **maximum of sequential phases**, with the actual overlapping model weights added inside each phase. Sampling steps are sequential and do not multiply resident peak.
- Frozen CPU rows are bounded by the profile (three FP32 native fields per cached row, plus explicitly bounded prompt embeddings). Loader staging/serialization copies and the largest published shard are included in host subtotals. Host cache/page residency and kernel workspaces vary, so these are planning allowances, not an allocator theorem.

Final GPU budget is `ceil_to_4GiB(1.25×GPU subtotal+2GiB)`; host is `ceil_to_4GiB(1.25×host subtotal+4GiB)`. The explicit25% plus runtime reserve covers allocator fragmentation, CUDA context/libraries, kernel workspaces, small FP32 islands and Python/serialization overhead. These chosen reserve multipliers are explicit planning assumptions; architecture metadata alone cannot prove every allocator or fused-kernel peak. It is not borrowed from scheduler admission caps, card size or global free-memory floors. Do not add every row's peak together for sequential phases; parallel workers do add their simultaneous requirements.

This profile's text-state allowance is **58,720,256 bytes** (0.055 GiB): conservative returned text KV. It is already included in the phase or host allowance, not added twice. Text-only encoding has no generated-token loop. If the actual encoder returns KV state, it is explicitly included as `2×layers×B×KV_heads×tokens×head_dim×dtype_bytes`; cache-disabled encoders allocate no persistent autoregressive KV. Recurrent/linear-attention state is accounted separately where applicable. Arbitrary output-token generation and image-conditioned encoders are outside these profiles.

## Sources and reproducibility

- [configs/anima/model.lock.json](configs/anima/model.lock.json)
- [lumen_studio/backends/anima.py](lumen_studio/backends/anima.py)
- [lumen_studio/particles.py](lumen_studio/particles.py)
- [lumen_studio/engine_training.py](lumen_studio/engine_training.py)
- [Captured architecture, published file/index sizes and arithmetic](https://github.com/HyperGAN/anima-particle-sliders/blob/791a80a4f38a9b8cb096d719b6758a79325bd7d2/docs/memory/source-facts.json) retains exact model revisions, metadata SHA256s and direct Hugging Face config URLs. No weights were downloaded or opened for this calculation.
- Optimizer facts: the archived ParticleGAN release `recipes.py` (`bcap`/`bispf_optimized`, lines1435–1451), `optim/dualnorm.py` momentum/state branch, and `optim/direction_blend.py` FP64 normals. These are part of the dependency selected by the repository's existing core lock; their source facts are recorded in the combined calculation report.

Documentation was calculated from source and published metadata on 2026-11-14. No model construction, import of Torch/Diffusers, forward pass, benchmark, sampling, training or new GPU work was performed.

## Modal pilot for a 512 px Turbo prompt pair

Use [the measured box](configs/anima/modal-boxes.json) for **one A10, one
physical CPU core and 3072 MiB of host RAM**. The launcher sets the CPU
and memory requests equal to their limits. This profile covers Turbo v1.1
with the pinned conversion, one whole-scene pair, both 10-step trajectories,
CFG 1, a BF16 frozen model, gradient checkpointing, batch two and 32 fresh
joint2 updates. It includes writing FULL and RAW and reloading the scoped RAW.
The 768 px planning budgets above still apply to larger training jobs.

The catalog identifies a fresh conversion using the ParticleGAN 0.20.0 requirements lock.
The measurements below used the [previous training environment](https://github.com/HyperGAN/anima-particle-sliders/blob/9e47f7f/configs/anima/requirements.lock).
Only the conversion's environment stamp changed in this profile. Remeasure on
the updated engine before treating these timings as current. The single-pair
profile does not size a multi-worker fit.

On 2026-12-14 the worker mounted weights prepared and verified on CPU. Every
trial used a fresh GPU container and checked the teacher cache against the
native model. The table reports time from worker entry through the first
completed update, plus queue-inclusive time from submitting the call. An
already built CUDA image and staged weights are prerequisites.

| A10 CPU / host request | Seed | First update in worker | From submission | Completed runs and replay |
| --- | ---: | ---: | ---: | --- |
| 1 / 2 GiB | 42 | No update | Timed out | Reached optimizer setup, then hit the 480 s execution timeout |
| 1 / 3 GiB | 42 | 54 s | 143 s | 4 paired scenes, 210 s in worker |
| 1 / 3 GiB | 74 | 48 s | 80 s | 8 paired scenes, 221 s in worker |
| 1 / 3 GiB | 94 | 46 s | 102 s | 8 paired scenes, 225 s in worker |
| 0.5 / 3 GiB | 94 | 49 s | 109 s | 8 paired scenes, 228 s in worker |
| 1 / 4 GiB | 74 | 53 s | 56 s | 8 paired scenes, 236 s in worker |
| 1 / 4 GiB | 94 | 47 s | 79 s | 8 paired scenes, 226 s in worker |
| 2 / 6 GiB | 74 | 53 s | 142 s | 8 paired scenes, 228 s in worker |

Three separate fits completed with 3 GiB and one core. A half-core
request also completed once and took longer for seed 94. These are Modal
scheduler settings. Process RSS including mapped files can be higher.
The CUDA allocator reserved up to 7064 MiB on the 3 GiB runs. This measures
the A10 allocator only.

The training prompts described a fishing village in color and in monochrome.
At strength 1, the one-core 3 GiB fits reduced mean per-pixel RGB range by
21.5% across four held-out scenes for seed 42, then 31.5% and 18.0% on
the same eight other scenes for seeds 74 and 94. Each number averages
the per-scene relative reductions against a matched strength-zero render.
All three fits reduced color on every scene. The first zero render after
loading each RAW matched the corresponding unloaded pixels exactly.
Other concepts, longer fits, provider judging and multi-scene searches
still need separate checks.

### Compare Turbo and Base with the saved slider attached

Keep **A10, one core and 3 GiB** for both short examples. Each version
finished at 2.5 GiB with one core. Base also finished at half a core
with 3 GiB. The one-core 3 GiB trials cost less overall.

On Turbo, one core with 2.5 GiB started sooner but playback alone grew
from 47.9 to 98.3 seconds. Half a core with 2.5 GiB also finished all
eight held-out pairs at both strengths, with 17.04% less color at 1×.
The smaller host cost 28% more than the one-core 3 GiB reference.
This was one fit. Dispatch took 3.4 seconds versus 55.9 seconds on the
reference. Once inside the worker, update one took 48.6 seconds versus
46.1 seconds on the reference. Reserve 3 GiB for the repeated configuration.

[Playback records](configs/anima/modal-playback.json) pin the measured
Turbo conversion and the prompts, seeds and charges for these trials.
The Base workload comes from [the Base profile](configs/anima/modal-boxes.json).
Keep the measured Turbo identity separate from the current training lock.
The checks bind the older environment to the portable conversion.

**First** starts at function submission, including queue time. **With setup**
starts when the app is created. **Timed USD** prices the update and playback
intervals together at the requested worker rate. **App USD** is the whole
app charge before credits, including teacher preparation, export and
sampling. Add separate checkpoint staging and storage when needed. A
timeout has a charge even when the worker returns no finished comparison.

#### Turbo with 32 updates

Each fit used seed 94 and the same eight held-out scenes. After reload the
worker sampled strength zero and both 0.5× and 1×. The table reports the
mean relative reduction in RGB range at 1×. T4 completed the job but cost
about 3.5 times the selected A10 trial.

| Trial | GPU / CPU / GiB | First s | With setup s | Updates s | Playback s | Timed USD | App USD | Less color |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r20-anima-3 | A10 / 1 / 3 | 102.0 | 103.4 | 135.5 | 47.9 | 0.05407 | 0.06722 | 18.05% |
| r20-anima-half | A10 / 0.5 / 3 | 108.8 | 110.1 | 134.3 | 48.2 | 0.05261 | 0.06832 | 19.12% |
| turbo-a10-01 | A10 / 1 / 2.5 | 58.7 | 60.1 | 133.3 | 98.3 | 0.06803 | 0.08467 | 18.54% |
| turbo-a10-03 | A10 / 0.5 / 2.5 | 52.0 | 53.4 | 134.4 | 105.3 | 0.06882 | 0.08629 | 17.04% |
| turbo-t4-02 | T4 / 1 / 3 | 205.8 | 208.5 | 730.9 | 464.3 | 0.20294 | 0.23359 | 18.20% |

#### Base with 24 updates

Each complete fit rendered the first two held-out scenes at strength
zero and 1× with the native 35-step sampler. Every complete job in both
tables also checked an unloaded render against its matching strength-zero
control. The longer T4 run reached the first update in 600.2 s and completed both pairs. It cost 4.3 times the selected A10 run.

| Trial | GPU / CPU / GiB | First s | With setup s | Updates s | Playback s | Timed USD | App USD | Less color |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reg-a10-05 | A10 / 1 / 3 | 79.1 | 80.8 | 104.3 | 43.6 | 0.04360 | 0.06430 | 12.56% |
| reg-a10-06 | A10 / 0.5 / 3 | 181.0 | 182.8 | 109.7 | 43.4 | 0.04413 | 0.06703 | 13.44% |
| reg-a10-02 | A10 / 1 / 2.5 | 80.7 | 82.8 | 162.9 | 65.8 | 0.06716 | 0.08877 | 12.20% |
| reg-a10-04 | A10 / 2 / 2.5 | 87.6 | 89.6 | 223.8 | 79.6 | 0.09308 | 0.11751 | 13.60% |
| reg-a10-03 | A10 / 1 / 2 | Timeout at 470 s | — | — | — | — | 0.13991 | — |
| reg-t4-07 | T4 / 1 / 3 | Timeout at 735 s | — | — | — | — | 0.12620 | — |
| reg-t4-08 | T4 / 1 / 3 | 600.2 | 601.9 | 519.4 | 530.6 | 0.17829 | 0.27572 | 12.55% |

## Official Anima Base on Modal with native non-Turbo replay

On 14 December 2026 two fits completed with **one A10, one physical
CPU core and a 3072 MiB host memory request and limit**. Two more completed
at 2560 MiB with one and two cores, costing $0.08877 and $0.11751.
The 2048 MiB attempt timed out. The 3072 MiB profile saved time and money.
The [profile](configs/anima/modal-boxes.json) binds the [portable Base
identity](configs/anima/modal-regular-base.lock.json), environment and runtime
digests, both tokenizer lengths and the sampler. The pilot ran with
[the earlier dependency lock](https://github.com/HyperGAN/anima-particle-sliders/blob/d767bbe407e6630f92454e2ada56aa81b1074777/configs/anima/requirements.lock)
and ParticleGAN 0.18.0. Recheck the updated engine separately. A custom DiT
or a different prepared model also needs a new measurement.

The fit used a whole-scene pair, BF16, gradient checkpointing, batch two,
24 joint2 updates and 512 × 512 images. Both teacher and held-out renders
used the regular 35-step DPM++ 2M simple sampler with CFG 4.5 and shift 3.
The worker saved a full checkpoint, exported the particle RAW and reloaded
it. Two unseen prompts each ran at strength zero and one with matched
seeds. A fifth render without an adapter exactly matched the first control.

| Phase | Elapsed seconds | Peak sampled device MiB |
| --- | ---: | ---: |
| Loading and saving | 24.99 | 7,229 |
| Teachers and training, including 104.33 s of optimization | 142.85 | 7,229 |
| Controls including one unloaded render | 22.41 | 7,211 |
| RAW reload and active renders | 21.16 | 7,211 |

The repeat reached the first update 79.07 seconds after function submission.
App setup added 1.74 seconds for a total of 80.81 seconds from launch.
The worker ran for 215.17 seconds and the app cost **$0.06430**, including
preparation, backprop and replay. The earlier run with image preparation
took 152.51 seconds from launch and cost $0.06931. Small gaps between
instrumented phases are omitted. Host limits on Modal may exclude mapped
file pages. Measure physical RAM separately on other platforms.

The repeat reduced mean RGB range by 1.85% on a macaw and 23.28% on a
yellow car. Mean CLIP image similarity was 0.949. The earlier run reduced
color on the same two prompts. The small change on the macaw and limited
scene count leave transfer to other scenes and the default 832 × 1216
workload open.

### App Turbo at a smaller host limit

One A10 with one core and 2560 MiB also finished the 32-update, 512 px
app Turbo panel. Saving the adapter and rendering eight paired scenes
at two active strengths took 281.56 seconds of total worker time. The
first update came after 58.70 seconds from submission. The strongest
dose reduced color in all eight scenes by 18.54% on average. The result
transfer failed after the files were committed. All 29 files were
recovered and verified. At $0.08467 for the app this exceeded the
3072 MiB reference ($0.06722), so the reference stays at 3072 MiB.

## Turbo comparison fits with saved particle replay

Three independent apps ran in parallel on 14 December 2026. Each completed
32 native updates at 512 px on one A10, one physical CPU core and 3072 MiB of
host RAM with equal requests and limits. Each exported a fresh RAW and
reloaded it before three matched pairs of ten-step Turbo renders. One extra
unloaded image matched strength zero pixel for pixel in each run.

| Comparison | Rank | Critic width | First update | Backprop | Replay | Peak device | App USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gmix | 8 | 48 | 55.7 s | 150.8 s | 12.9 s | 7157 MiB | 0.06137 |
| Cycle28 paired | 16 | 128 | 54.1 s | 152.4 s | 13.6 s | 7295 MiB | 0.06211 |
| Paired challenger | 16 | 512 | 56.7 s | 155.5 s | 13.5 s | 7303 MiB | 0.06317 |

First update starts at GPU submission. One shared CPU conversion added
98.9 seconds of wall time and about $0.0054 across all three runs. Each app
also took 4–5 seconds to prepare. App prices include setup, teaching, training,
saving, controls and attached sampling. Replay includes the unloaded check and
loading the saved RAW. Device samples include resident weights and can miss
short spikes. Mapped checkpoint pages took process RSS up to about 10 GiB.

For the [fixed panel](configs/anima/modal-comparison-panel.json), the mean
relative reduction in color was 26.6%, 37.8% and 14.3% in table order.
Each pair moved toward grayscale. Composition could change too. These are
short one-seed probes, with no result for a 448-update fit. The gmix row used
the supported scoped comparison architecture. The retired training command
remains disabled.

[Measured settings](configs/anima/modal-boxes.json) bind the three distinct
recipes, the [tested engine](https://github.com/HyperGAN/anima-particle-sliders/tree/d767bbe407e6630f92454e2ada56aa81b1074777)
and both tokenizer counts. Recheck on another engine or new workload. These are
the smallest completed boxes tried for this panel. Smaller limits are untested.

## Worker cost through saved slider replay

The 14 December 2026 measurements use the actual app charge for the complete job.
The fit and replay estimates use the recorded GPU, CPU and RAM cost per hour,
multiplied by the interval in seconds and divided by 3,600. Both estimates
are already included in the app charge.

| Profile | GPU, host GiB | App setup + time to first update | Fit USD | Replay USD | App USD |
| --- | --- | ---: | ---: | ---: | ---: |
| `anima-2b-non-turbo` | A10, 3 | 80.806 s | 0.03076 | 0.01285 | 0.06430 |
| `anima-2b-gmix` | A10, 3 | 60.527 s | 0.04445 | 0.00380 | 0.06137 |
| `anima-2b-v2` | A10, 3 | 58.895 s | 0.04492 | 0.00400 | 0.06211 |
| `anima-2b-paired-candidate` | A10, 3 | 60.674 s | 0.04586 | 0.00398 | 0.06317 |

Fit covers the recorded training loop and its internal setup.
Replay includes matched controls and generation with the saved particle adapter.
The startup column includes this app’s setup. Any separate weight preparation
job has its own duration and cost.

## Measured Sliders provider jobs

The [provider catalog](docs/modal-provider.json) covers the following fixed
GPU jobs measured on December 14, 2026. Each job trained a particle, saved
it, reloaded it and sampled against matched controls. Check the exact
`workload` and checkpoint before using these observations for planning.
Fresh training defaults can differ from the measured formulation.

| App model | Trial | GPU / cores / host MiB | Train MiB | Sample MiB | Attached MiB | Job max MiB | First s | App USD | Screen |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `anima-2b` | `r20-anima-3` | A10 / 1 / 3072 | 7,233 | 7,365 | — | 7,365 | 101.98 | 0.06722 | `image_pass` |
| `anima-2b-non-turbo` | `reg-a10-05` | A10 / 1 / 3072 | 7,229 | 7,211 | 7,211 | 7,229 | 79.07 | 0.06430 | `image_pass` |

* `anima-2b` used `joint2`, `bf16`, 32 updates and 8 matched pairs.
* `anima-2b-non-turbo` used `joint2`, `bf16`, 24 updates and 2 matched pairs.

These early GPU runs recorded event snapshots. A dash means
the worker measured paired scenes together, so attached-only use is unknown.

**Train** covers teacher preparation and fit. **Sample** covers both arms and
**Attached** isolates active generation where available. The job maximum
includes setup, export and reload. Readings can miss spikes. **First** runs
from submission through update one. App USD includes training and all replay
before credits. These observations leave general memory budgets unchanged.

See the [field guide](https://github.com/HyperGAN/particle-slider-runner/blob/develop/docs/provider-metrics.md)
for startup clocks, wall time, itemized charges, evidence and measurement limits.
