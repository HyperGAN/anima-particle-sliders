"""The released LoRA hook must preserve the explicit two-matrix operation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import pytest
from torch import nn
from safetensors.torch import save_file, load_file
from release_tools.distill import attach_lora, save_loras, particle_sample_path, comfy_name
from lumen_studio.alpha_adapter import export_with_alpha, AlphaParticleAdapter, read_metadata
from lumen_studio.particles import ParticleAdapter
from particle_io import ParticleNetwork


def test_lora_delta_and_zero(tmp_path):
    torch.manual_seed(71)
    model=nn.Module();model.projection=nn.Linear(12,16,bias=False)
    down=torch.randn(8,12);up=torch.randn(16,8)
    file=tmp_path/'lora.safetensors'
    save_file({'projection.lora_A.weight':down,'projection.lora_B.weight':up},str(file))
    x=torch.randn(2,3,12);base=model.projection(x)
    for strength in (0,1,3,5):
        handles=attach_lora(model,file,strength)
        actual=model.projection(x)
        expected=base+strength*((x@down.T)@up.T)
        assert torch.equal(actual,expected)
        for h in handles:h.remove()
        assert torch.equal(model.projection(x),base)


def test_fractional_sample_paths_do_not_collide_with_off(tmp_path):
    paths = [particle_sample_path(tmp_path, 'bad-intent', 0, s, '.png') for s in (0, .5, 1)]
    assert len(set(paths)) == 3
    assert paths[1].name == 'str0.5.png'
    assert paths[1].with_suffix('.json').name == 'str0.5.json'


@pytest.mark.parametrize("ema", [False, True])
def test_alpha_export_comfy_particle_and_lora_agree(tmp_path, ema):
    torch.manual_seed(91)
    model=nn.Module();model.to_q=nn.Linear(12,16,bias=False)
    original=ParticleAdapter(model)
    for b in original.branches:
        nn.init.normal_(b.up.weight)
    teacher=tmp_path/'teacher.safetensors'
    original.export(teacher,model_identity={'model':'test'},normalization={'test':True},
                    manifest_hash='a'*64,step=1600,ema=original.state_dict() if ema else None)
    alpha_file=tmp_path/'alpha.safetensors'
    export_with_alpha(teacher,alpha_file,alpha=23.08072421821097)
    adapted=AlphaParticleAdapter(model)
    adapted.load_export(alpha_file,model_identity={'model':'test'})
    assert read_metadata(alpha_file)["weights"] == ("ema" if ema else "live")
    network=ParticleNetwork(load_file(str(alpha_file)),read_metadata(alpha_file))
    x=torch.randn(2,3,12)
    assert torch.equal(adapted.branches[0](x,adapted.particles),network.branches[0](x,network.particles))
    down=torch.randn(8,12)
    save_loras(adapted,[down],tmp_path,'bad-intent',alpha_file)
    native=load_file(str(tmp_path/'native/bad-intent.safetensors'))
    comfy=load_file(str(tmp_path/'comfyui/bad-intent.safetensors'))
    prefix='diffusion_model.'+comfy_name('to_q')
    assert torch.equal(native['to_q.alpha'],comfy[prefix+'.alpha'])
    assert torch.equal(native['to_q.lora_A.weight'],comfy[prefix+'.lora_down.weight'])
    assert torch.equal(native['to_q.lora_B.weight'],comfy[prefix+'.lora_up.weight'])
    base=model.to_q(x)
    for s in (0,1):
        handles=attach_lora(model,tmp_path/'native/bad-intent.safetensors',s)
        expected=base+(s*23.08072421821097/8)*((x@down.T)@original.branches[0].up.weight.T)
        assert torch.equal(model.to_q(x),expected)
        for h in handles:h.remove()


@pytest.mark.parametrize("teacher_args", [{"joint2": True}, {"winner": True}], ids=["joint2", "cycle28"])
def test_rank16_distillation_scores_the_exported_rank8_lora(tmp_path, teacher_args):
    from release_tools.distill import fit

    model = nn.Module()
    model.to_k = nn.Linear(16, 16, bias=False)
    adapter = ParticleAdapter(model, **teacher_args)
    nn.init.eye_(adapter.branches[0].up.weight)
    teacher = tmp_path / "teacher.safetensors"
    adapter.export(teacher, model_identity={"model": "test"}, normalization={"test": True},
                   manifest_hash="a" * 64, step=1)

    # With identity inputs and up projection, the ridge solve shrinks each
    # diagonal entry equally. Only the first eight survive compression.
    x = torch.eye(16)
    y = torch.diag(torch.arange(16, 0, -1).float())
    dev = 2 * x, 2 * y
    downs, report = fit(adapter, [(x, y)], [dev])
    save_loras(adapter, downs, tmp_path, "ridge", teacher)
    path = tmp_path / "native/ridge.safetensors"
    native = load_file(str(path))
    comfy = load_file(str(tmp_path / "comfyui/ridge.safetensors"))
    down, up = native["to_k.lora_A.weight"], native["to_k.lora_B.weight"]
    assert down.shape == (8, 16) and up.shape == (16, 8)
    assert torch.equal(down, comfy["diffusion_model.k_proj.lora_down.weight"])
    assert torch.equal(up, comfy["diffusion_model.k_proj.lora_up.weight"])
    assert native["to_k.alpha"] == comfy["diffusion_model.k_proj.alpha"] == 8

    inputs, routed = dev
    target = routed * (8 / 16)
    expected = target / (1 + report["projections"][0]["ridge"])
    expected[8:] = 0
    base = model.to_k(inputs)
    hooks = attach_lora(model, path, 1)
    try:
        delta = model.to_k(inputs) - base
    finally:
        for hook in hooks:
            hook.remove()
    torch.testing.assert_close(delta, expected)
    relative_mse = (delta - target).square().sum() / target.square().sum()
    assert report["heldout_projection_relative_mse"] == pytest.approx(relative_mse.item())


@pytest.mark.parametrize('alpha',[float('nan'),float('inf'),0.,-1.])
def test_invalid_lora_alpha_is_rejected(tmp_path,alpha):
    model=nn.Module();model.projection=nn.Linear(12,16,bias=False)
    path=tmp_path/'invalid.safetensors'
    save_file({'projection.lora_A.weight':torch.randn(8,12),
        'projection.lora_B.weight':torch.randn(16,8),'projection.alpha':torch.tensor(alpha)},str(path))
    with pytest.raises(ValueError,match='alpha'):
        attach_lora(model,path,1)
    assert not model.projection._forward_hooks

@pytest.mark.parametrize("shape", [(10, 4), (4, 10)])
def test_distill_ridge_minimizes_output_space_loss(shape):
    from release_tools.distill import fit_projection

    rng = torch.Generator().manual_seed(118)
    x = torch.randn(shape, generator=rng, dtype=torch.float64)
    y = torch.randn(shape[0], 3, generator=rng, dtype=x.dtype)
    up = torch.randn(5, 3, generator=rng, dtype=x.dtype)
    up[:, 0] *= .01
    down, ridge = fit_projection(x, y, up)
    error = ((x @ down.T - y) @ up.T).square().sum()
    scale = up.square().sum() / up.shape[1]
    grad = (up.T @ up) @ (x @ down.T - y).T @ x + ridge * scale * down
    assert error.isfinite() and grad.abs().max() < 1e-9


def test_collect_uses_all_seed_shards_and_recorded_positions():
    from types import SimpleNamespace
    from release_tools.distill import collect
    model = nn.Module()
    model.to_q = nn.Linear(12, 16, bias=False)
    adapter = ParticleAdapter(model)
    cache = type("Cache", (list,), {})()
    cache.index = {"shards": [{"row": "one scene", "count": 1}, {"row": "one scene", "count": 2}]}
    calls = []
    for position in (0, 1, 9):
        latent = torch.zeros(1, 11, 12)
        cache.append(dict(trajectory="positive" if position == 9 else "neutral", position=position,
                          latent=latent, timestep=position, embedding=None))
    def predict(latent, timestep, _):
        calls.append(timestep)
        model.to_q(latent)
    (x, y), = collect(SimpleNamespace(transformer=model, device="cpu", predict=predict),
                      adapter, cache, training=True, tokens_per_case=5)
    assert calls == [0, 9] and x.shape == (10, 12) and y.shape[0] == 10
