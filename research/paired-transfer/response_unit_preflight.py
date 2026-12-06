"""Check matched physical fields through one complete native update before the GPU sweep."""
import argparse
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys

from effect_trials import run
from reachability_screen import read, save
from response_units import BASE, HIGH, LOW, NOISE, SHUFFLED

ARMS = (BASE,HIGH,NOISE,LOW,SHUFFLED)
SEED = 41009


def one(root, arm):
    path = root/arm/"one.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        run(arm,"quadrant",SEED,path,"cpu",1,True,True,observe_ticks=(1,))
    row = read(path)
    assert row["recipe"]==arm and row["seed"]==SEED and row["steps"]==1
    assert row["training_method"]=="stock-unified_v17"
    for name,digest in row["archive"].items():
        assert hashlib.sha256((path.with_suffix(".weights")/name).read_bytes()).hexdigest()==digest
    return row


def main(root):
    root.mkdir(parents=True,exist_ok=True)
    def worker(arm):
        subprocess.run([sys.executable,str(Path(__file__).resolve()),str(root),"--arm",arm],check=True)
        return arm,one(root,arm)
    with ThreadPoolExecutor(2) as pool:
        rows=dict(pool.map(worker,ARMS))
    summaries={}
    for ordinary,normalized in ((BASE,HIGH),(NOISE,LOW)):
        a,b=rows[ordinary],rows[normalized]
        assert a["data_sha256"]==b["data_sha256"] and a["geometry"]["coordinate_mode"]==b["geometry"]["coordinate_mode"]
        ra,rb=a["response_units"],b["response_units"]
        assert ra["physical_noise"]==rb["physical_noise"] and ra["response_scale"]==1.
        assert max(ra["equivalence"]["max_field_abs_error"],rb["equivalence"]["max_logit_abs_error"])<1e-6
        ta,tb=ra["trace"][0],rb["trace"][0]
        fa,fb=a["loss_paths"][0]["field"],b["loss_paths"][0]["field"]
        ratio=tb["g_fake_rms"]/ta["g_fake_rms"]
        assert abs(ratio*rb["response_scale"]-1)<1e-5
        summaries[normalized]=dict(plain=ordinary,same_physical_noise=rb["physical_noise"],
            unit_size=rb["response_scale"],actual_fake_rms_ratio=ratio,
            plain_penalty=ta["d_penalty"],normalized_penalty=tb["d_penalty"],
            plain_direct_field_grad_norm=fa["direct_norm"],normalized_direct_field_grad_norm=fb["direct_norm"],
            plain_direct_physical_grad_norm=fa["direct_norm"]/ra["response_scale"],
            normalized_direct_physical_grad_norm=fb["direct_norm"]/rb["response_scale"])
    result=dict(verified=True,seed=SEED,effect="quadrant",cells=summaries,
                archives={k:v["archive"] for k,v in rows.items()})
    save(root/"verified.json",result)
    print(result["cells"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--arm",choices=ARMS)
    a=p.parse_args()
    if a.arm:one(a.root.resolve(),a.arm)
    else:main(a.root.resolve())
