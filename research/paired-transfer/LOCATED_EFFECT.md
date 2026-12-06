# Measuring the requested effect at the requested location

The toy keeps the same three teachers, training scenes, frozen transformer, stock adversarial update and calibration grid. A candidate sees the neutral caption and latent. The evaluator has the positive captions, teacher fields and intended masks. Cached paired teacher fields supervise the adversarial training game.

Version 1 admitted a spatial false positive. An evaluation-only control applied the correct teacher edit everywhere. It scored 96.26 out of 100 averaged over two seeds and all three effects.

Version 2 measures dose agreement at each spatial site. The error is the produced change minus the actual teacher change at the same dose. Inside the requested region, project that error onto the local teacher change over channels. Outside, project it onto the corresponding local change from the unmasked teacher. Sum squared projected errors across sites before taking a square root. Normalize each error by the reference norm in its region. This prevents opposite errors at different locations from cancelling. Subtract each relative error from one and clip to the unit interval. Empty outside regions have full outside agreement. The localized teacher can itself propagate outside its starting mask. Matching that propagation earns full credit.

The per-scene dose score is inside agreement times outside agreement times a collateral factor. The factor is 0.9 plus 0.1 divided by the sum of one and residual orthogonal error energy relative to intended inside energy. This gives a correct effect with arbitrarily large orthogonal scene changes a score of at least 90. Half and full doses receive weights of one and two. Each effect contributes equally to the final 0–100 score. One gain per effect and trained seed is chosen on 64 calibration scenes. Evaluation uses 128 other scenes.

Run the sham suite before the candidate comparison. It checks the exact teacher, zero, overshoot, missed half dose, an unrelated perturbation, diffuse and wrong-quadrant teachers and opposed local dose errors. The comparison freezes source hashes and requires 95 on the independent five-seed toy confirmation for a solution. It compares an upstream learned neutral-caption residual against both the original W128 generator and a position-routing control. All three use the same paired W128 critic and schedule.

    python research/paired-transfer/located_shams.py /path/to/validation.json
    python research/paired-transfer/located_screen.py /path/to/study /path/to/validation.json

The study saves each native RAW adapter and readings under both scoring protocols. Each finished run has a sibling weights directory containing the adapter, engine and scoped sidecars, and the result with their SHA-256 hashes. Repeating an old seed produces a new fit. The earlier temporary training directories cannot supply the original weights.

## Dual-field toy study

A second candidate learns two quantities from the flattened neutral caption. A 64-wide MLP edits the caption. Another 64-wide MLP returns sixteen mixing logits. A softplus scalar scales the sigmoid of these logits. The candidate blends the frozen field evaluated on the original caption with the field evaluated on the learned caption edit. The dial scales the caption edit before the second evaluation. Dial zero takes the exact frozen path. The implementation gives the stock routed particle bank one live rank-16 residual on the caption edit. This preserves the stock particle prior and removes internal attention hooks. Neither network takes a target caption, prescribed token index or target mask.

The control averages the same sixteen logits before the sigmoid. It has the same learned parameter count and can vary the overall mixing coefficient by scene. The comparison also trains the original W128 and a separately labeled 512-step supervised diagnostic. Only adversarial fits can qualify. One development seed screens for a 90-point three-effect average, an 85-point quadrant score and a 15-point localization advantage over the global control. The toy confirmation uses five additional seeds and the frozen 95-point solution criterion.

    python research/paired-transfer/located_shams.py /path/to/dual-audit.json
    python research/paired-transfer/dual_field_screen.py /path/to/dual-study /path/to/dual-audit.json

## Target-conditioned score gradients

For the separable critic, holding the generated field and neutral fixed also fixes the score gradient over the generated field. Changing the reference can change the score, its weight in the adversarial loss, and later discriminator learning. The new critic couples a learned representation of each candidate–neutral pair to its reference–neutral pair at the same site. It preserves the scalar shared-encoder term and adds a spectrally normalized bilinear projection. A learned bounded gain gives that projection initial spectral magnitude 0.1. A matched control applies a fixed derangement to the sixteen reference site features. All three arms use the learned spatial dual-field generator.

The probe moves a target edit by two columns while holding the candidate, neutral, noise realization and critic weights fixed. It measures the rotation of the candidate score gradient and the alignment of that gradient change with the target displacement. The public GAN loss can additionally reweight examples. Trained effect and probe readings on held-out scenes determine admission to fresh-seed toy confirmation.

    python research/paired-transfer/located_shams.py /path/to/reference-audit.json
    python research/paired-transfer/reference_screen.py /path/to/reference-study /path/to/reference-audit.json

## Shared displacement before model precision conversion

The teacher adds its edit to the original neutral FP32 caption, then casts the result for the frozen BF16 transformer. An adapter operating solely on already-rounded caption tokens can acquire a measurable numerical error, even when supplied with the exact edit and location in an evaluation-only diagnostic. The precision witness runs both casting orders through the native prediction entry point. All measured training and held-out targets retain their original definitions.

The shared-displacement generator learns one token-by-channel edit and a positive scene-dependent magnitude. Its particle bank has one routed branch on a constant query, so its contribution to the edit is shared by every scene. A rank-four spatial mask and a positive learned scalar set where and how much of the edited field appears. The original neutral caption always drives the frozen model. A matched null routes the magnitude and mask from a deterministic, unrelated synthetic neutral caption. Its 64-label-free-caption bank comes from a separate fixed seed and supplies no additional target examples. A third arm keeps the unrestricted caption editor and uses the same pre-cast path. All three use the existing W128 paired critic and stock adversarial updates.

The mask-only evaluation permutes masks among held-out scenes while preserving each caption, its displacement magnitude and its selected dial. Exact teacher coefficients are confined to the separate precision audit.

    python research/paired-transfer/precision_reach.py native-precision.json
    python research/paired-transfer/shared_displacement_screen.py study validation.json native-precision.json

## Shared displacement with a reference-conditioned critic

This study tests whether changing both the generator and the critic helps the same toy. All arms use the same original-precision shared-caption displacement and rank-four spatial mask. Three fresh stock fits per development fixture use the aligned local reference head, the same head with shuffled reference sites, and the original paired critic. A 512-step field-regression diagnostic measures the same generator’s fit independently. The stock fits use batch two, 448 updates and sigma 0.15. They export their RAW weights and their quadrant critic state. The score, effect-specific gates and independent confirmation are in `shared_reference_screen.py`. The development seeds are 22003, 33427 and 33547. The five confirmation seeds are disjoint from the development fixtures and the other active critic study.

## Does a critic recognize the right dose?

On seed 24247 the trained site-aligned critic preferred the correct quadrant over an equally strong change elsewhere on 125 of 128 held-out native scenes. The original and site-shuffled critics each preferred it on 65. Every scene averaged 16 common-noise draws at the training sigma of 0.15. The aligned critic also preferred double the true dose over the exact dose on all 128 scenes. This evaluates the frozen discriminator. The fitted generator itself produced a weak change. The archived checkpoints can be audited with `rank_trained_critics.py QUADRANT_FOLDER OUTPUT.json`.

The new critic compares learned per-site candidate and reference features using signed and absolute feature differences and a trainable spectrally normalized relation head. Both branches use the same learned context and state. A conditional discriminator-only diagnostic trains four critics under two synthetic training-field regimes, then checks whether they rank dose and location correctly on untouched native scenes. All eight use 64 D updates, 64 training scenes and the recipe D loss, penalty and optimizer. The unused generator takes zero updates. Controlled negatives and their diagnostic scores give no credit toward stock adversarial confirmation.

## Following the native generator update

The live loss-path diagnostic uses the same quadrant fixture, seed 22003 and stock generator fit as the edit-coordinate study. It compares the learned edit-coordinate critic, its shuffled-reference control and the earlier width-128 local reference critic. The observer reads the existing pair of critic forwards during a generator update. It obtains the gradient of the complete adversarial scalar with respect to the fake field and the part that flows through the fake logits. Their difference includes every path that bypasses those logits. The measurement also projects those vectors through the generator into the learned mask and shared displacement, then records the actual optimizer step in those parameters. Norm ratios can exceed one when two components oppose one another. Signed projections onto the same-noise target error preserve that distinction.

Run `loss_path_screen.py DIRECTORY` for 16-step instrumented and plain CPU fits. Each pair must return identical RAW generator and critic tensors and identical calibrated held-out scores. Run `loss_path_long.py DIRECTORY` with the same directory and Neon's recorded answer in `neon/answer.md` for independent matched GPU fits. All three critics receive 64 steps. The 448-step comparison opens if the edit critic's mean logit-path projection toward the native field error exceeds the shuffled control at the predeclared ticks. The GPU pairs repeat the exact-weight parity check at each horizon. These single-fixture measurements diagnose how a score gradient reaches the trained generator. Only the separate five-seed held-out protocol can establish a qualifying slider.

## Response units at matched physical noise

The engine adds the field error divided by its response scale to a draw of Gaussian noise. The paired critic multiplies that sample by the response scale and adds the reference field. At fixed physical noise, two response scales therefore produce the same physical candidate before the first optimizer step. The stock penalty, conditional loss and optimizer can still depend on engine coordinates.

The matched experiment compares a response scale of one with the root-mean-square edit across the 512 training rows. Each scale is tested at physical noise 0.15 and at noise equal to the training edit RMS. A shuffled-site control uses normalized response units at the lower physical noise. Its higher-noise counterpart opens if the aligned high-noise cell clears its matched-control gate. Each fit uses the original freely signed quadratic critic, shared generator, 448 stock updates and the original three-effect held-out score.

Run `response_unit_preflight.py DIRECTORY/preflight` to check one complete native step per initial arm. Run `response_unit_screen.py DIRECTORY SHAM_VALIDATION_JSON` with the recorded Neon receipt in `DIRECTORY/neon` to launch the matched screen. Each RAW archive records both scales, the engine's actual noise, same-noise equivalence errors, numerical guard readings and training edit-support energy at steps 1, 16 and 448. Held-out location is measured independently on the final trained slider. Numerical divergence has its own per-fit record.

## Giving the through-critic signal greater weight

At the same physical noise of 0.15, a separate study uses an engine response scale of 10 with sigma 0.015. The first native step must preserve physical candidates and initial scores, increase the fraction of the field gradient passing through the critic and improve the actual displacement-update direction. The matched 448-step quadrant comparison reuses the unit-one baseline fits and includes newly trained aligned and shuffled critics at scale ten and the missing unit-one shuffle. It samples the live gradient paths again at steps 64, 224 and 448. Advancement requires a five-point quadrant gain over the matched shuffle on both development backbones and a win over the aligned unit-one baseline, followed by five fresh three-effect tests.
