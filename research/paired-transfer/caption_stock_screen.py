"""Test neutral-only caption transforms with matched native ParticleGAN optimizer updates."""
import argparse
import fcntl
import os
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from located_score import PROTOCOL
from located_screen import digest
from reachability_screen import HERE, PRODUCT, launch_fit, read, save

SEEDS = (46301, 46411)
ARMS = ("identity", "neutral", "misoriented", "diagonal")


def fits(folder, basis, steps):
    pairs = [(s, law) for law in ARMS for s in SEEDS]

    def work(pair):
        s, law = pair
        gpu = (SEEDS.index(s) + ARMS.index(law)) % 2
        recipe = "caption-" + law
        path = folder/"constant"/recipe/f"{s}.json"
        path.parent.mkdir(parents=True,exist_ok=True)
        failure = path.with_suffix(".diverged.json")
        b = basis/f"neutral-{s}.json"
        if not path.exists() and not failure.exists():
            command = [sys.executable, "-u", str(HERE/"effect_trials.py"), "--recipe", recipe, "--effect",
                "constant", "--seed", str(s), "--steps", str(steps), "--extended", "--located", "--record-divergence",
                "--caption-basis", str(b), "--output", str(path)]
            with path.with_suffix(".log").open("a") as log:
                launch_fit(command,gpu,dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),log)
        if failure.exists():return (s, law), dict(diverged=read(failure))
        q = read(path)
        assert (q["protocol"],q["steps"],q["recipe"],q["training_method"]) == (PROTOCOL,steps,recipe,"stock-unified_v17")
        c = q["caption_probe"]
        assert c["basis_sha"] == digest(b) and len(c["first_50_step_reference_cosines"]) == 50
        assert digest(path.with_suffix(".weights")/"raw.safetensors") == q["archive"]["raw.safetensors"]
        return (s,law), dict(score=q["score"],data=q["data_sha256"],initial=c["initial"],cosine=c["final_caption_cosine"],
                movement=c["cumulative_update_reference_cosine"],reference=c["reference_truth_cosine"],
                optimizer=c["optimizer"],proof=digest(path))
    with ThreadPoolExecutor(2) as pool:
        pairs = dict(pool.map(work,pairs))
    results={str(s):{law:pairs[s,law] for law in ARMS} for s in SEEDS}
    for arms in results.values():
        ok=[a for a in arms.values() if "diverged" not in a]
        if ok and any((v["initial"],v["data"],v["optimizer"]) != (ok[0]["initial"],ok[0]["data"],ok[0]["optimizer"]) for v in ok):
            raise ValueError("Initial generators, critics, RNG, optimizer or data differ")
    return results


def main(folder,basis):
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        physical = read(basis/"decision.json")
        if not physical["optimizer_gate"]:raise ValueError("Physical finite-response gate did not pass")
        protocol=dict(benchmark=PROTOCOL,seeds=list(SEEDS),law=list(ARMS),effect="constant",steps=[50,3000],
            neutral_basis=digest(basis/"decision.json"),source={str(p.relative_to(PRODUCT)):digest(p) for p in (
                Path(__file__),HERE/"effect_trials.py",HERE/"conditioned_caption_probe.py",PRODUCT/"lumen_studio/coordinate_gate.py")},
            title="Anchored caption-coordinate learning under the stock optimizer",
            criterion="Require +0.05 shared edit cosine over both identity and isospectral random rotation on both backbones "
                      "after 50 stock updates. Training and checkpoint initialization are matched. If passed, rerun all four "
                      "arms for 3000 updates; report calibrated effect transitions. A constant-effect test cannot qualify a model.")
        if (folder/"protocol.json").exists() and read(folder/"protocol.json")!=protocol:
            raise ValueError("Stock caption direction protocol changed")
        save(folder/"protocol.json",protocol)
        if (folder/"decision.json").exists():return
        first=fits(folder,basis,50)
        gate=all(all("diverged" not in a for a in r.values()) and
                 all(r["neutral"]["cosine"] >= r[k]["cosine"]+.05 for k in ("identity","misoriented"))
                 for r in first.values())
        result=dict(optimizer_gate=gate,first_50=first,solved=False,promoted=None)
        save(folder/"screen.json",result)
        if gate:result["long"]=fits(folder/"long",basis,3000)
        save(folder/"decision.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path);p.add_argument("basis",type=Path)
    a=p.parse_args();main(a.folder.resolve(),a.basis.resolve())
