"""Make a training-only rate choice and run the unmodified stock toy entry point."""
import argparse
import subprocess
import sys
from pathlib import Path

from training_support_rate import before_fit, choose_row
from generator_rate_screen import EFFECTS, SCALAR_GAIN, record
from reachability_screen import HERE, read, save


def fit(seed,effect,steps,output,device):
    output.parent.mkdir(parents=True,exist_ok=True)
    decision=before_fit(seed,effect,device)
    choice=output.with_suffix(".assignment.json")
    if choice.is_file() and read(choice)!=decision:
        raise ValueError("Training fields no longer match the frozen rate choice")
    save(choice,decision)
    factor=decision["factor"]
    cmd=[sys.executable,"-u",str(HERE/"effect_trials.py"),"--recipe",SCALAR_GAIN,"--seed",str(seed),
         "--effect",effect,"--steps",str(steps),"--device",device,"--extended","--located",
         "--generator-rate-factor",str(factor),"--output",str(output)]
    if not output.is_file() and not output.with_suffix(".diverged.json").is_file():
        subprocess.run(cmd,check=True)
    arm=f"scalar-{factor}x"
    choose_row(decision,{arm:record(output,seed,effect,arm,steps)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--effect",choices=EFFECTS,required=True)
    p.add_argument("--steps",type=int,default=448)
    p.add_argument("--device",default="cuda:0")
    a=p.parse_args()
    fit(a.seed,a.effect,a.steps,a.output,a.device)
