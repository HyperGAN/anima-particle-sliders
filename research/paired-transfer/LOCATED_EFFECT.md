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

## Native caption basis before learning

The spatial-basis preflight measures four fixed perturbations of the neutral caption. A fixed random orthogonal basis of four-token, 16-channel directions is selected independently of the teacher, data and backbone. Each native basis field is the frozen transformer's response to a perturbed caption at dose 0.5 minus its response to the original caption, on the same latent and timestep.

On 64 calibration scenes the projection measures how much teacher residual energy those four fields span with independent coefficients at every site. The control ties its four coefficients across sites within the scene. Both are diagnostic least-squares projections. The trained generator would have to infer its coefficients from neutral inputs alone. The predeclared lower bound is 25% captured energy and a nonzero spatial Jacobian across all eight trajectory/timestep strata, on two backbones and all three effects.

## Training the additive native basis

The spatial generator retains the shared caption displacement, learned gate and mask. It also learns four signed coefficients at each site from the neutral caption. Each multiplies a native frozen field difference along one of the predeclared caption perturbations. The control has the same parameters and bases and averages its coefficients across sites. The coefficients initialize at zero and the overall initial field matches the unedited transformer. Their gradients can be nonzero on the first update, including when the shared displacement is zero. Four caption perturbations run as a single additional batched transformer call. Slider strength scales each caption perturbation before evaluating the field.

The matched screen uses fresh RAW generator and W128 aligned-critic fits with 448 stock steps. A fixed training panel records coefficient-gradient norms and alignment of the induced spatial field change with the needed correction at five updates. A held-out replay permutes only the centered coefficient maps while preserving their scene-specific means and all shared edits. To advance, the trained spatial generator must gain 20 quadrant points over the tied generator on each development backbone and improve the three-effect mean over both controls.
