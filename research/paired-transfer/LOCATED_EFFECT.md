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

## Sparse caption splits and learned spatial patterns

A multi-output tree trained on 64 neutral captions and their observed spatial field changes recovered 380 of 384 held-out quadrant masks across three independent backbones. Pairing the same captions with unrelated training fields recovered 26. The native quadrant scores with a separately supplied exact edit were 99.22, 98.44 and 99.22. This supervised diagnostic tests whether the training data contain the location information. Run it with `field_information.py OUTPUT.json`.

The learned-router comparison gives each of three soft splits access to every signed neutral-caption coordinate. Four learned vectors supply the spatial patterns. The edit goes through the frozen backbone with the original caption precision. During the comparison the matched null deterministically permutes feature order separately for every neutral caption on the routing path. The editor sees the original caption in both arms. Independent small random leaf weights break symmetry at initialization. Split temperature increases from 1 to 8 across each fit and the final temperature is exported with the weights.

Six field-regression fits on three development seeds first test whether this parameterization can learn location. A successful diagnostic starts fresh stock adversarial fits with the same architecture and paired W128 critic. Only adversarial results on fresh seeds qualify for the five-seed criterion. The decision thresholds and the mask-gradient measurements at steps 64 and 256 are recorded in `leaf_screen.py`.

## Learning the caption edit from training fields

The `edit_identification.py` diagnostic uses the same 64 training scenes, 64 calibration scenes, 128 held-out scenes and native half/full dose metric. It trains a single 4×16 displacement, a positive global amplitude and a small caption-dependent magnitude for 448 paired-field regression updates. A cross-validated location tree reads ground-truth field differences on training scenes and only the neutral caption on new scenes. An equal-budget control reassigns whole training-scene field changes, preserving the neutral field, timestep and trajectory position. Every model starts at zero displacement. This diagnostic contributes no adversarial leaderboard credit.

Run `python research/paired-transfer/edit_identification.py OUTPUT --effect quadrant` from the product environment. Other supported effects are `constant` and `context`. Each arm saves its weights, location tree, calibration curve and held-out score. The proposed stock coordinate-system comparison requires both constant and quadrant to reach 90 on this diagnostic with mean full-dose cosine at least 0.95.
