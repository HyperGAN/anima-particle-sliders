"""Choose between two stock sliders using predictions on withheld training scenes."""
import math
import torch


@torch.inference_mode()
def choose(cache):
    index = cache.index
    shards = index["shards"]
    if index["identity"]["split"]!="train" or len(shards)!=16:
        raise ValueError("The rule requires sixteen separate exposed training scenes")
    folds = [None,None]
    i = 0
    for shard_id,shard in enumerate(shards):
        fold = (shard_id//4)%2
        for _ in range(shard["count"]):
            row = cache[i]
            i += 1
            neutral,positive = row["neutral"],row["positive"]
            if neutral.shape!=positive.shape or neutral.ndim<3 or neutral.shape[0]!=1:
                raise ValueError("Expected a single pair of equally shaped channel-first fields")
            channels = neutral.shape[1]
            x = neutral.detach().cpu().double().movedim(1,-1).reshape(-1,channels)
            delta = positive.detach().cpu().double().movedim(1,-1).reshape(-1,channels)-x
            if not torch.isfinite(delta).all() or not torch.isfinite(x).all():
                raise ValueError("The training cache contains a nonfinite field")
            x = torch.cat((x,torch.ones_like(x[:,:1])),dim=1)
            gram,cross,energy = x.T@x,x.T@delta,delta.square().sum()
            if folds[fold] is None:
                folds[fold] = [gram,cross,energy]
            else:
                for target,part in zip(folds[fold],(gram,cross,energy),strict=True):
                    target.add_(part)
    if i!=len(cache) or any(f is None for f in folds):
        raise ValueError("Inconsistent training-shard counts")
    errors=[]
    energies=[]
    for held in (0,1):
        train_gram,train_cross,_ = folds[1-held]
        gram,cross,energy = folds[held]
        beta = torch.linalg.pinv(train_gram,hermitian=True,rtol=1.e-10)@train_cross
        sse = (energy-2*(beta*cross).sum()+(beta*(gram@beta)).sum()).item()
        if sse < -1.e-9*max(1.,energy.item()):
            raise ValueError("Invalid residual sum of squares")
        errors.append(max(0.,sse))
        energies.append(energy.item())
    if min(energies)<=0:
        raise ValueError("Both scene folds require a nonzero measured edit")
    fraction=1-math.fsum(errors)/math.fsum(energies)
    return dict(role="neutral-field-affine" if fraction>.5 else "scalar-2x", explained=fraction,
        threshold=.5,total_training_rows=i,folds=[[s for s in range(16) if (s//4)%2==f] for f in (0,1)],
        withheld_error=errors,withheld_edit_energy=energies,teacher=index["fingerprint"],inputs=index["input_fingerprint"])
