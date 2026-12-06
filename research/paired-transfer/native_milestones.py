"""Atomic, RAW and optimizer-state milestones for uninterrupted fixed-horizon toy training."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from lumen_studio.cache import TargetCache
from lumen_studio.contracts import atomic_json, file_hash
from lumen_studio_scoped.training import Checkpoint


class Milestones:
    def __init__(self,dest,ticks,*,recipe,seed,effect,horizon):
        if tuple(sorted(set(ticks)))!=tuple(ticks) or not ticks or ticks[0]<1 or ticks[-1]!=horizon:
            raise ValueError("Milestones must increase to the original horizon")
        self.root=dest.with_suffix(".milestones")
        self.root.mkdir(parents=True,exist_ok=True)
        self.ticks=tuple(ticks)
        self.identity=dict(recipe=recipe,seed=seed,effect=effect,horizon=horizon,ticks=list(ticks))
        spec=self.root/"identity.json"
        if spec.exists() and json.loads(spec.read_text())!=self.identity:
            raise ValueError("The retained training horizon or dataset differs")
        if not spec.exists():atomic_json(spec,self.identity)

    def cache(self,build):
        directory=self.root/"train-cache"
        if not directory.exists():
            with TemporaryDirectory(dir=self.root) as tmp:
                target=Path(tmp)/"training"
                build(target)
                target.rename(directory)
        return TargetCache(directory)

    def latest(self):
        last=None
        for tick in self.ticks:
            path=self.root/str(tick)
            if not path.exists():break
            receipt=json.loads((path/"receipt.json").read_text())
            if receipt["identity"]!=self.identity or receipt["step"]!=tick:
                raise ValueError("Milestone identity differs")
            for name,sha in receipt["hashes"].items():
                if file_hash(path/name)!=sha:raise ValueError(f"Invalid retained {name}")
            last=receipt
        if last is None:return None,{}
        full=self.root/str(last["step"])/"full.pt"
        return Checkpoint(str(full),full.stat().st_size,last["hashes"]["full.pt"]),last["metrics"]

    def capture(self,owner,tick,metrics,elapsed):
        if tick not in self.ticks:return
        if owner.step!=tick or owner.options["total_steps"]!=max(1024,self.identity["horizon"]):
            raise ValueError("Cannot archive a different optimizer step or schedule")
        with TemporaryDirectory(dir=self.root) as tmp:
            stage=Path(tmp)/"state";stage.mkdir()
            pin=owner.save()
            shutil.copyfile(pin.path,stage/"full.pt")
            owner.export(stage/"raw.safetensors")
            hashes={p.name:file_hash(p) for p in stage.iterdir()}
            if hashes["full.pt"]!=pin.sha256:raise ValueError("FULL snapshot copy changed")
            counts={k:metrics[k] for k in ("d_loss","g_loss","g_row_exposures","d_row_exposures")}
            if counts["g_row_exposures"]!=tick*owner.game.batch_size:raise ValueError("Exposure count differs")
            atomic_json(stage/"receipt.json",dict(step=tick,identity=self.identity,hashes=hashes,
                         metrics=counts,elapsed_seconds=elapsed,schedule_horizon=owner.options["total_steps"]))
            stage.rename(self.root/str(tick))
