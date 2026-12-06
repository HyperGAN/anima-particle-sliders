import torch

from field_predictability import choose


class Cache(list):
    pass


def example(sign):
    rows = Cache()
    rows.index = dict(identity=dict(split="train"),shards=[dict(count=2) for _ in range(16)],
                      fingerprint="t",input_fingerprint="i")
    g = torch.Generator().manual_seed(162)
    for scene in range(16):
        for _ in range(2):
            x=torch.randn(1,3,3,5,generator=g)
            delta=torch.zeros_like(x)
            delta[:,0]=.25*sign(scene)*x[:,2]+.125
            rows.append(dict(neutral=x,positive=x+delta))
    return rows


def test_affine_field_generalizes_when_its_operator_is_shared():
    record=choose(example(lambda scene:1))
    assert record["explained"]>0.999999 and record["role"]=="neutral-field-affine"
    assert len(set(record["folds"][0])|set(record["folds"][1]))==16


def test_holding_out_whole_scenes_rejects_a_fold_specific_map():
    record=choose(example(lambda s:1 if (s//4)%2 else -1))
    assert record["explained"]<0 and record["role"]=="scalar-2x"
