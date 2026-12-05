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

## Learning a spatial mask from 64 scenes

A 512-step supervised component probe uses the same backbone, scenes, training optimizer and budget as the dense-mask diagnostic on seed 22003. Two pooled caption representations control a low-parameter separable spatial mask. Both pools have a learned position bias over every neutral token. The row and column gates use continuous coordinates and the second pool sets amplitude. The matched null sees the fixed average neutral caption from the training cache when constructing its mask. Both editors still see each scene's neutral caption.

The diagnostic replays each frozen adapter and substitutes the true caption edit or true spatial mask one at a time. The actual training objective only sees the original paired fields. The readings distinguish the learned edit direction from learned location and quantify the training-to-held-out gap. This supervised probe cannot qualify a solution or appear as an adversarial win.

    python research/paired-transfer/field_component_probe.py fit.json swap-results.json
    python research/paired-transfer/mask_reachability.py study dense-control.json dense-swaps.json sham-validation.json
