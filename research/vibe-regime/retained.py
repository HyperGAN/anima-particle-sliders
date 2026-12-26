"""Resolve a retained checkpoint from a run's committed observations and update journal."""

from lumen_studio.study.outputs import read
from lumen_studio.study.training import arm_path, check_failed_arm


# An observation may still be missing after the optimizer committed the RAW.
def saved(arm, step):
    observation = None
    for name in (f"previews/{step}.json", f"fit/{step}.json", f"updates/{step:06d}.json"):
        path = arm / name
        if path.is_file():
            record = read(path)
            if "raw" in record:
                if record.get("step", step) != step or (observation is not None and
                        observation["raw"]["sha256"] != record["raw"]["sha256"]):
                    raise ValueError(f"Conflicting retained checkpoint at {path}")
                if observation is None:
                    observation = record
    return observation


def checkpoint(root, training, step, rates_hint=None, *, for_selection=False):
    def selected(arm, record):
        if for_selection:
            check_failed_arm(arm)
        return record

    for path in (root / f"result-{step}.json", training / f"regime-rates-{step}.json"):
        if path.is_file():
            receipt = read(path)
            arm = arm_path(training, receipt["rates"])
            record = saved(arm, step)
            # The published teacher may be a calibrated copy of this optimizer checkpoint.
            parent = receipt.get("training_raw", receipt.get("raw"))
            if record is None or (parent is not None and parent["sha256"] != record["raw"]["sha256"]):
                raise ValueError(f"Selected rate arm differs from the retained checkpoint at {step}")
            return selected(arm, record)
    records = [(arm, row) for arm in sorted((training / "rates").glob("*/")) if (row := saved(arm, step)) is not None]
    if len(records) == 1:
        return selected(*records[0])
    if records:
        # Legacy character runs pin a fixed arm. Modern runs can pin it in the final result.
        result = root / "result.json"
        rates = rates_hint or (read(result)["rates"] if result.is_file() else None)
        if rates is None and not (root / "spec.json").exists() and not (root / "search-scenes.json").exists():
            rates = dict(g=.00075, d=.009, particle=.03)
        if rates is not None:
            arm = arm_path(training, rates)
            if (record := saved(arm, step)) is not None:
                return selected(arm, record)
        raise ValueError(f"Multiple rate arms retain update {step} without a selected arm")
    raise ValueError(f"No retained RAW at update {step}")
