"""Test whether enlarging the engine unit gives a more useful first generator step."""
import argparse
from pathlib import Path

from effect_trials import run
from located_screen import digest
from reachability_screen import read, save
from response_units import BASE, LARGE

SEED=41009


def main(folder, sibling):
    folder.mkdir(parents=True,exist_ok=True)
    reference=sibling/"preflight"/BASE/"one.json"
    base=read(reference)
    path=folder/"quadrant"/LARGE/f"{SEED}.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        run(LARGE,"quadrant",SEED,path,"cpu",1,True,True,observe_ticks=(1,))
    candidate=read(path)
    for entry in (base,candidate):
        assert entry["seed"]==SEED and entry["effect"]=="quadrant" and entry["steps"]==1
        assert entry["training_method"]=="stock-unified_v17"
    assert base["data_sha256"]==candidate["data_sha256"]
    for loc,entry in ((path,candidate),(reference,base)):
        assert all(digest(loc.with_suffix(".weights")/name)==v for name,v in entry["archive"].items())
    b,c=base["loss_paths"][0],candidate["loss_paths"][0]
    check=candidate["response_units"]["equivalence"]
    assert base["response_units"]["physical_noise"]==candidate["response_units"]["physical_noise"]==.15
    penalty=candidate["response_units"]["trace"][0]["d_penalty"]
    criteria=dict(physical_field=check["max_field_abs_error"]<1e-6,physical_logits=check["max_logit_abs_error"]<1e-7,
                  logit_dominant=c["field"]["logit_over_total"]>=.60,
                  better_displacement=c["displacement"]["update_error_direction_cosine"]>b["displacement"]["update_error_direction_cosine"],
                  finite_penalty=0<=penalty<1e4)
    info=dict(passed=all(criteria.values()),criteria=criteria,scope="single-step diagnostic",seed=SEED,
            data_sha256=base["data_sha256"],equivalence=check,physical_noise=.15,
            rows={BASE:b,LARGE:c},receipts={BASE:digest(reference),LARGE:digest(path)},
            penalties={BASE:base["response_units"]["trace"][0]["d_penalty"],LARGE:penalty})
    save(folder/"gate.json",info)
    if not info["passed"]:
        save(folder/"decision.json",dict(stage0=info,eligible=False,solved=False,promoted=None))
    print(criteria,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("folder",type=Path);ap.add_argument("sibling",type=Path)
    args=ap.parse_args();main(args.folder.resolve(),args.sibling.resolve())
