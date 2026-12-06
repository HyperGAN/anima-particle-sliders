"""Fit the real A/B recipes to 48 stock updates on the three existing toy backbones."""
import argparse
import fcntl
from pathlib import Path

from located_score import PROTOCOL
from located_screen import digest
from mask_free_noise_screen import DEV
from portable_critic_screen import EFFECTS, FULL, phase, summarize
from reachability_screen import HERE, PRODUCT, read, save

ARMS = ("baseline", FULL)


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    with (out/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        paths = (Path(__file__), HERE/"effect_trials.py", HERE/"toy.py", HERE/"located_score.py",
                 HERE/"portable_critic_screen.py", PRODUCT/"lumen_studio_scoped/training.py")
        spec = dict(metric=PROTOCOL, seeds=list(DEV), effects=list(EFFECTS), arms=list(ARMS),
                    updates=48, schedule_horizon=1024, batch=2,
                    question="Does the selected toy reproduce the base's early lead on real iris training fields?",
                    readout="Replay half and full strength on one position per scene, using (scene*7+3) modulo the "
                            "number of frozen training positions. Compare the first 16 training scenes and the 128 "
                            "separate held-out scenes. Compute the signed projection onto the full teacher edit "
                            "by summing inner products and teacher energy within each fit. Report equal-weight "
                            "means across fits. The calibrated located-effect score remains the primary toy rank.",
                    source={str(p.relative_to(PRODUCT)):digest(p) for p in paths})
        if (out/"protocol.json").exists() and read(out/"protocol.json") != spec:
            raise ValueError("Early toy readout protocol changed")
        save(out/"protocol.json", spec)
        rows=phase(out, DEV, {}, arms=ARMS, workers=4, steps=48)
        save(out/"early-evidence.json", rows)
        save(out/"early-scores.json", summarize(rows, ARMS))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out.resolve())
