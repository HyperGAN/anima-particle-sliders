# Measuring the requested effect at the requested location

The toy keeps the same three teachers, training scenes, frozen transformer, stock adversarial update and calibration grid. A candidate sees the neutral caption and latent. The evaluator has the positive captions, teacher fields and intended masks. Cached paired teacher fields supervise the adversarial training game.

Version 1 admitted a spatial false positive. An evaluation-only control applied the correct teacher edit everywhere. It scored 96.26 out of 100 averaged over two seeds and all three effects.

Version 2 measures dose agreement at each spatial site. The error is the produced change minus the actual teacher change at the same dose. Inside the requested region, project that error onto the local teacher change over channels. Outside, project it onto the corresponding local change from the unmasked teacher. Sum squared projected errors across sites before taking a square root. Normalize each error by the reference norm in its region. This prevents opposite errors at different locations from cancelling. Subtract each relative error from one and clip to the unit interval. Empty outside regions have full outside agreement. The localized teacher can itself propagate outside its starting mask. Matching that propagation earns full credit.

The per-scene dose score is inside agreement times outside agreement times a collateral factor. The factor is 0.9 plus 0.1 divided by the sum of one and residual orthogonal error energy relative to intended inside energy. This gives a correct effect with arbitrarily large orthogonal scene changes a score of at least 90. Half and full doses receive weights of one and two. Each effect contributes equally to the final 0–100 score. One gain per effect and trained seed is chosen on 64 calibration scenes. Evaluation uses 128 other scenes.

Run the sham suite before the candidate comparison. It checks the exact teacher, zero, overshoot, missed half dose, an unrelated perturbation, diffuse and wrong-quadrant teachers and opposed local dose errors. The comparison freezes source hashes and requires 95 on the independent five-seed toy confirmation for a solution. It compares an upstream learned neutral-caption residual against both the original W128 generator and a position-routing control. All three use the same paired W128 critic and schedule.

    python research/paired-transfer/located_shams.py /path/to/validation.json
    python research/paired-transfer/located_screen.py /path/to/study /path/to/validation.json

The study saves each native RAW adapter and readings under both scoring protocols. Each finished run has a sibling weights directory containing the adapter, engine and scoped sidecars, and the result with their SHA-256 hashes. Repeating an old seed produces a new fit. The earlier temporary training directories cannot supply the original weights.
