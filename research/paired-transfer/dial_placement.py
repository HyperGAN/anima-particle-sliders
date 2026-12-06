"""Compare where the user dial acts in an already-trained two-forward slider."""
import argparse
import fcntl
import hashlib
import math
from pathlib import Path
from statistics import fmean

import torch

from effect_trials import Scenes, train_scale
from generator_rate_screen import DEV, EFFECTS
from located_score import PROTOCOL, references, scene_values
from located_screen import digest
from lumen_studio.particles import ParticleAdapter
from reachability_screen import HERE, PRODUCT, read, save
from studio_trajectory_screen import checked_fit
from toy import COSMOS, UNET, GAINS, VARIATION, runtime, trajectory
from two_backbone_trajectory import SEEDS

MODES = ("caption", "split", "output")
DIALS = (*GAINS, 6., 7., 8., 9., 10.)
ARM = "scalar-2x"


def evaluate(rt, adapter, data, scale, calibration=None):
    panel = data.panel(rt,scale)
    ref = references(rt,data,scale,panel)
    result = {}
    fixed = {}
    for mode in MODES:
        endpoints = {}
        def endpoint(dose):
            if dose in endpoints:
                return endpoints[dose]
            inside = {"caption":dose,"split":math.sqrt(dose),"output":1.}[mode]
            outside = {"caption":1.,"split":inside,"output":dose}[mode]
            def field(x,t,c):
                base = rt.predict(x,t,c)
                delta,gain = adapter.field_blend(c.float(),adapter.branches[0],adapter.particles)
                shifted = rt.predict(x,t,c.float()+inside*delta)
                return (base+outside*(gain*(shifted-base))).to(rt.dtype).float()
            with rt.mixer.scales({}):
                points = trajectory(rt,data.x,data.tokens,predict=field)[1]
            if dose==1.:
                if mode=="caption":
                    with rt.mixer.scales({VARIATION:1.}):
                        native = trajectory(rt,data.x,data.tokens)[1]
                    torch.testing.assert_close(points,native,rtol=0,atol=0)
                    fixed["unit"]=native
                else:
                    torch.testing.assert_close(points,fixed["unit"],rtol=0,atol=0)
            endpoints[dose] = points
            return points
        def score(dial):
            half,full = (scene_values(panel[3],panel[4+i],endpoint(s),ref[i],data.mask)[0]
                         for i,s in enumerate((dial/2,dial)))
            return dict(score=(100*(half+2*full)/3).mean().item(),half=100*half.mean().item(),full=100*full.mean().item())
        if calibration is None:
            curve = {d:score(d)["score"] for d in DIALS}
            dial = max(curve,key=lambda d:(curve[d],-d))
            result[mode]=dict(dial=dial,curve=[curve[d] for d in DIALS])
        else:
            result[mode]=dict(selected=score(calibration[mode]["dial"]),unit=score(1.))
    return result


@torch.inference_mode()
def replay(path,seed,effect,family,times,device):
    record = checked_fit(path,seed,effect,ARM,times,backbone=family)
    if "score" not in record:
        return dict(status="diverged",receipt=record)
    rt=runtime(seed,device,backbone=family,trajectory_schedule="studio10")
    rt.identity.update(protocol="multi-effect-v1")
    try:
        train,cal,held = (Scenes.make(seed+offset,n,rt.device,effect) for offset,n in ((10000,64),(20000,64),(30000,128)))
        identity=hashlib.sha256()
        for data in (train,cal,held):
            for field in (data.x,data.tokens,data.mask,data.gate):
                identity.update(field.cpu().numpy().tobytes())
        scale,*_=train_scale(rt,train,effect)
        original=read(path)
        if (rt.identity!=record["model"] or identity.hexdigest()!=record["data"]
                or scale!=original["train_norm"]["scale"]):
            raise ValueError("Frozen backbone, original scenes or training normalization differs")
        raw=path.with_suffix(".weights")/"raw.safetensors"
        adapter=ParticleAdapter.for_export(rt.transformer,raw).to(rt.device)
        adapter.load_export(raw,model_identity=rt.identity)
        rt.mixer.add(VARIATION,adapter)
        calibration=evaluate(rt,adapter,cal,scale)
        scores=evaluate(rt,adapter,held,scale,calibration)
        for measured,target in zip(calibration["caption"]["curve"],original["calibration"],strict=True):
            if abs(measured-target["score"])>1e-6:
                raise ValueError("Original calibration curve did not replay")
        if (calibration["caption"]["dial"]!=record["selected_dial"]
                or abs(scores["caption"]["selected"]["score"]-record["score"])>1e-6
                or abs(scores["caption"]["unit"]["score"]-record["unit_score"])>1e-6):
            raise ValueError("Original held-out curve did not replay")
        return dict(status="measured",receipt=record,calibration=calibration,scores=scores)
    finally:
        rt.mixer.close()


def summarize(rows):
    if any(cell["status"]!="measured" for effects in rows.values() for cell in effects.values()):
        return dict(complete=False,passes=False)
    result={}
    for mode in MODES:
        def mean(cells,kind,key):
            return fmean(v["scores"][mode][kind][key] for v in cells)
        all_cells=[v for effects in rows.values() for v in effects.values()]
        result[mode]=dict(mean=mean(all_cells,"selected","score"),unit=mean(all_cells,"unit","score"),
            nominal_half=mean(all_cells,"unit","half"),nominal_full=mean(all_cells,"unit","full"),
            by_effect={e:mean([v[e] for v in rows.values()],"selected","score") for e in EFFECTS},
            by_seed={s:mean(v.values(),"selected","score") for s,v in rows.items()})
    base,output=result["caption"],result["output"]
    wins=sum(v>base["by_seed"][s] for s,v in output["by_seed"].items())
    if any(abs(v["nominal_full"]-base["nominal_full"])>1e-9 for v in result.values()):
        raise ValueError("Nominal full-strength endpoint changed")
    passes=(output["mean"]>=base["mean"]+1 and output["nominal_half"]>=base["nominal_half"]+1
            and wins>=(2 if len(rows)==3 else 4)
            and all(output["by_effect"][e]>=base["by_effect"][e]-2 for e in EFFECTS))
    return dict(complete=True,passes=passes,paired_wins=wins,scores=result)


def main(root,sources,device):
    root.mkdir(parents=True,exist_ok=True)
    with (root/"study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=dict(metric=PROTOCOL,arm=ARM,modes=list(MODES),dials=list(DIALS),development=list(DEV),
            confirmation=list(SEEDS),families=[COSMOS,UNET],effects=list(EFFECTS),
            intervention="Replay the same 448-update scalar RAW at every positive setting. The original dial scales the caption displacement. The output dial scales the resulting velocity displacement. The split diagnostic applies the square root of the dial to both. Every method is identical at nominal full strength and uses the same two frozen evaluations.",
            gate="Test the output dial against the original on the three development Cosmos backbones. Require +1 calibrated overall, +1 at nominal halfway, wins on 2/3 models and no effect losing more than two points. Only then repeat unchanged on the five untouched-by-this-study Cosmos and five conditional U-Net confirmation models, requiring 4/5 wins separately in each family. The split dial is descriptive; it cannot advance by selection. Real Studio promotion is a separate registered comparison.",
            source={str(p.relative_to(PRODUCT)):digest(p) for p in (Path(__file__),HERE/"located_score.py",HERE/"toy.py",
                    HERE/"effect_trials.py",PRODUCT/"lumen_studio/particles.py")})
        if (root/"protocol.json").is_file() and read(root/"protocol.json")!=protocol:
            raise ValueError("Dial placement registration changed")
        save(root/"protocol.json",protocol)
        times=read(sources/"cycle-studio-tenstep/pilot.json")["teacher_timesteps"]
        def stage(name,family,seeds):
            rows={}
            repo=sources/("cycle-studio-tenstep" if family==COSMOS else "cycle-tenstep-backbones")
            for seed in seeds:
                rows[str(seed)]={}
                for effect in EFFECTS:
                    source=repo/name/effect/ARM/f"{seed}.json"
                    target=root/name/family/effect/f"{seed}.json"
                    target.parent.mkdir(parents=True,exist_ok=True)
                    if not target.exists():
                        save(target,replay(source,seed,effect,family,times,device))
                    cell=read(target)
                    if cell["receipt"]!=checked_fit(source,seed,effect,ARM,times,backbone=family):
                        raise ValueError("Archived adapter has changed")
                    rows[str(seed)][effect]=cell
            return summarize(rows)
        development=stage("development",COSMOS,DEV)
        save(root/"screen.json",development)
        confirmation={family:stage("confirmation",family,SEEDS) for family in (COSMOS,UNET)} if development["passes"] else {}
        save(root/"decision.json",dict(development=development,confirmation=confirmation,qualifies=bool(confirmation) and
                                        all(v["passes"] for v in confirmation.values())))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("sources",type=Path)
    p.add_argument("--device",default="cuda:0")
    args=p.parse_args()
    main(args.root,args.sources,args.device)
