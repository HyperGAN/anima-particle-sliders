from copy import deepcopy

import torch

from lumen_studio.particles import ParticleAdapter
from lumen_studio.shared_displacement import CYCLE28_READOUTS
from toy import COSMOS,UNET,VARIATION,runtime,scenes


@torch.no_grad()
def test_native_readout_uses_frozen_source_and_preserves_active_cycle28(tmp_path):
    for family in (COSMOS,UNET):
        rt=runtime(333,"cpu",family,trajectory_schedule="studio10")
        x,text,_,_=scenes(19,4,rt.device)
        t=rt.teacher_times[0]
        frozen=rt.predict(x,t,text)
        torch.manual_seed(21)
        original=ParticleAdapter(rt.transformer,winner=True)
        state=deepcopy(original.state_dict())
        for arm in CYCLE28_READOUTS:
            torch.manual_seed(21)
            adapter=ParticleAdapter(rt.transformer,winner=True,generator_variant=arm)
            assert original.names == adapter.names
            assert all(torch.equal(v,adapter.state_dict()[k]) for k,v in state.items())
            rt.mixer.add(VARIATION,adapter)
            with rt.mixer.scales({VARIATION:1}):
                assert torch.equal(frozen,rt.predict(x,t,text))
            # Make the two inputs observably distinct, then check the actual forward.
            for branch in adapter.branches:
                branch.up.weight.normal_(std=.15)
            with rt.mixer.scales({VARIATION:1}):
                edited=rt.predict(x,t,text)
            assert not torch.equal(edited,frozen)
            adapter.neutral_field.feature_weight.copy_(torch.eye(8)*.4)
            base_head=adapter.neutral_field(frozen)
            assert not torch.equal(base_head,adapter.neutral_field(edited))
            with rt.mixer.scales({VARIATION:1}):
                result=rt.predict(x,t,text)
                assert torch.equal(result,(edited+base_head).to(rt.dtype).float())
            with rt.mixer.scales({VARIATION:0}):
                assert torch.equal(frozen,rt.predict(x,t,text))
            archive=tmp_path/f"{family}-{arm}.safetensors"
            adapter.export(archive,model_identity=rt.identity,normalization={"test":True},manifest_hash="0"*64,step=1)
            restored=ParticleAdapter.for_export(rt.transformer,archive)
            restored.load_export(archive,model_identity=rt.identity)
            assert all(torch.equal(v, restored.state_dict()[k]) for k,v in adapter.state_dict().items())
            rt.mixer.remove(VARIATION)
