"""Compare reference alignment in the native critic while holding the signed generator fixed."""
import argparse
import fcntl
import json
from pathlib import Path

from coordinate_gate_screen import DivergedFits, phase
from linear_critic_proof import verify
from located_score import PROTOCOL
from located_screen import digest
from lumen_studio.edit_coordinate_critic import LINEAR_TRIALS
from reachability_screen import HERE, PRODUCT, EFFECTS, read, save

ALIGNED, PERMUTED = LINEAR_TRIALS
BASE = "factor-linear"
ARMS = {a:(a,448) for a in (ALIGNED,PERMUTED,BASE)}
DEV = (64103,64217)
FRESH = (65107,65213,65323,65431,65539)


def fit(folder, seeds, proofs):
    for seed in seeds:
        path=proofs/f"proof-{seed}.json"
        if not path.exists():
            verify(seed,proofs)
        proof=read(path)
        if proof["seed"]!=seed or proof["reference_gradient_rms"]<=0 or min(
            row["after_one"]["bank"] for row in proof["gradients"].values())<=0:
            raise ValueError("Native quadratic generator/critic preflight failed")
    result=phase(folder,seeds,ARMS,BASE,record_divergence=True)
    for arm in ARMS:
        for seed in seeds:
            for e in EFFECTS:
                f=folder/e/arm/f"{seed}.json"
                row=read(f);g=row["geometry"]
                if g["pair_trial"]!=arm:raise ValueError("Wrong trial label in exported receipt")
                if arm in LINEAR_TRIALS:
                    if (g["critic"],g["coordinate_mode"],g["hidden_layers"])!=("per-site-quadratic",LINEAR_TRIALS[arm],0):
                        raise ValueError("Wrong quadratic critic reached actual native fit")
                elif g["critic"]!="paired-form-mlp" or g["critic_width"]!=128:
                    raise ValueError("Wrong W128 critic reached matched control")
    return result


def main(folder,shams):
    lock=(folder/"run.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    receipt=read(folder/"neon/receipt.json")
    assert receipt["reported_model"]=="google/gemini-4-neon" and digest(folder/"neon/answer.md")==receipt["answer_sha256"]
    for n in ("toy.py","located_score.py","located_shams.py"):
        assert digest(HERE/n)==read(shams)["source"][n]
    files=[Path(__file__),*(HERE/n for n in ("linear_critic_proof.py","effect_trials.py","coordinate_gate_screen.py",
           "reachability_screen.py","toy.py","located_score.py","located_archive.py","shared_displacement_probe.py")),
           *(PRODUCT/n for n in ("lumen_studio/coordinate_gate.py","lumen_studio/edit_coordinate_critic.py",
           "lumen_studio/comparison.py","lumen_studio_scoped/training.py","lumen_studio/particles.py"))]
    spec=dict(primary=PROTOCOL,arms=ARMS,dev=DEV,fresh=FRESH,effects=EFFECTS,shams=digest(shams),neon=receipt["answer_sha256"],
        preflight="Use fresh disposable native owners. Verify initial G/D tensor identities, reference gradient derangement "
        "at fixed reconstructed candidate, actual normalization and nonzero mask and displacement gradients. The routed bank "
        "is connected but has exactly zero initial gradient behind the shipped zero-init up projection. Require a nonzero "
        "bank derivative after one disposable stock update. Every ranked fit starts afresh.",
        selection="Both dev seeds need mean >=75, quadrant >=65 with >=.70 energy inside, quadrant >=15 above both controls; "
        "constant and context each within two points of the W128 score or better. Each aligned three-effect mean must "
        "beat both controls. Confirm on five fresh backbones with equal-effect mean >=95 and >=4 paired wins over each control.",
        source={str(p.relative_to(PRODUCT)):digest(p) for p in files})
    p=folder/"protocol.json"
    if p.exists() and read(p)!=json.loads(json.dumps(spec)):raise ValueError("Sealed critic comparison changed")
    save(p,spec)
    if (folder/"decision.json").exists():return
    try:
        dev=fit(folder,DEV,folder/"preflight")
    except DivergedFits as failure:
        save(folder/"decision.json",dict(divergences=failure.args[0],solved=False,promoted=None));return
    checks={}
    for seed in DEV:
        r={a:dev[a]["seeds"][seed] for a in ARMS};new=r[ALIGNED];q=new["effects"]["quadrant"]
        checks[seed]=dict(mean=new["score"]>=75,quadrant=q>=65,inside=new["inside"]>=.70,
            local=all(q-r[a]["effects"]["quadrant"]>=15 for a in (BASE,PERMUTED)),
            matched=all(new["score"]>r[a]["score"] for a in (BASE,PERMUTED)),
            global_effects=all(new["effects"][e]>=r[BASE]["effects"][e]-2 for e in ("constant","context")))
    eligible=all(all(row.values()) for row in checks.values())
    result=dict(screen=dev,criteria=checks,eligible=eligible,solved=False,promoted=None)
    save(folder/"screen.json",result)
    if eligible:
        try:
            fresh=fit(folder/"confirmation",FRESH,folder/"preflight")
        except DivergedFits as failure:
            result["confirmation_divergences"]=failure.args[0]
        else:
            wins={a:sum(fresh[ALIGNED]["seeds"][s]["score"]>fresh[a]["seeds"][s]["score"] for s in FRESH) for a in (BASE,PERMUTED)}
            solved=fresh[ALIGNED]["score"]>=95 and min(wins.values())>=4
            result.update(confirmation=fresh,wins=wins,solved=solved,promoted=ALIGNED if solved else None)
    save(folder/"decision.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path);p.add_argument("shams",type=Path)
    a=p.parse_args();main(a.folder.resolve(),a.shams.resolve())
