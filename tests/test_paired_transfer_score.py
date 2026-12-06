"""The benchmark must penalize collateral scene changes even for a perfect edit component."""
from pathlib import Path

import pytest
import torch


def test_effect_primary_and_small_collateral_discount(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"research/paired-transfer"))
    from toy import scene_scores

    off = torch.zeros(4, 2)
    target = torch.tensor([[1., 0.]]).repeat(4, 1)
    assert scene_scores(off, target, target)[0].mean() == 1
    assert scene_scores(off, target, off)[0].sum() == 0
    assert scene_scores(off, target, 2*target)[0].sum() == 0
    on = target.clone()
    on[:, 1] = 1.
    measured,effect,match=scene_scores(off,target,on)
    torch.testing.assert_close(measured,torch.full_like(measured,.95))
    assert effect.mean() == 1 and match.mean() == .5


def test_measured_recipe_and_incumbent_settings():
    from lumen_studio.paired_profile import options
    assert options() == dict(sigma=.15, pair_width=128, pair_coordinates="absolute", paired_spectral_norm=True)
    receipt = dict(schema="anima-paired-challenger-v1", toy_decision_sha256="b"*64,
                   recipe=dict(sigma=.075, width=64, coordinates="edit"))
    assert options(receipt) == dict(sigma=.075, pair_width=64, pair_coordinates="edit", paired_spectral_norm=True)
    for invalid in (dict(toy_decision_sha256=""), dict(recipe=dict(receipt["recipe"], sigma=float("nan")))):
        with pytest.raises(ValueError):
            options(receipt | invalid)


def test_position_router_is_neutral_at_init_and_can_distinguish_identical_sites():
    from copy import deepcopy
    from lumen_studio.comparison import SequenceRouter
    torch.manual_seed(41)
    original = torch.nn.Sequential(torch.nn.Linear(16, 8))
    position = SequenceRouter(deepcopy(original), position_code=True)
    for shape in ((12,16), (2,5,16)):
        repeated = torch.ones(shape)
        torch.testing.assert_close(position(repeated), original(repeated))
    with torch.no_grad():
        position.network[0].weight[0,-4] = 1
    v = position(torch.ones(2,5,16))
    torch.testing.assert_close(v[:, -1, 0] - v[:, 0, 0], torch.tensor([2.,2.]))


def test_direction_and_oracle_scaling_are_evaluation_only(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'research/paired-transfer'))
    from effect_trials import response_diagnostics
    off = torch.zeros(2,1,1,1,2)
    target = off.clone()
    target[...,0] = 1
    on = target.clone()
    on[0] *= 2
    on[1] *= -1
    stats = response_diagnostics(off,target,on,target)
    assert stats['mean_cosine'] == 0 and stats['nonpositive_fraction'] == .5
    assert stats['norm_ratio_std'] == .5
    assert stats['per_scene_oracle_gain_score'] == 50.
    assert stats['output_energy_in_region'] == 1.


def test_spatial_text_residual_is_neutral_and_learns_through_neutral_inputs(monkeypatch,tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'research/paired-transfer'))
    from toy import runtime, scenes, VARIATION
    from lumen_studio.particles import ParticleAdapter
    rt=runtime(51,'cpu')
    x,text,_,_=scenes(52,2,rt.device)
    base=rt.predict(x,400.,text)
    model=ParticleAdapter(rt.transformer,winner=True,generator_variant='pos-txt-attn')
    rt.mixer.add(VARIATION,model)
    with rt.mixer.scales({VARIATION:1.}):
        pred=rt.predict(x,400.,text)
        torch.testing.assert_close(base,pred,atol=0,rtol=0)
        pred.square().sum().backward()
        assert model.velocity_text.out.weight.grad.abs().sum()>0
        with torch.no_grad():model.velocity_text.out.weight.normal_(std=.1)
        model.zero_grad()
        pred=rt.predict(x,400.,text)
        pred.square().sum().backward()
        assert all(p.weight.grad.abs().sum()>0 for p in (model.velocity_text.query,model.velocity_text.key,model.velocity_text.value))
    torch.testing.assert_close(rt.predict(x,400.,text),base,atol=0,rtol=0)
    raw=tmp_path/'spatial.safetensors'
    model.export(raw,model_identity=rt.identity,normalization={'scale':1.},manifest_hash='a'*64,step=1)
    reloaded=ParticleAdapter.for_export(rt.transformer,raw)
    reloaded.load_export(raw,model_identity=rt.identity)
    torch.testing.assert_close(reloaded.velocity_text.out.weight,model.velocity_text.out.weight)
    rt.mixer.close()


def test_position_null_stays_deterministic_per_caption_on_rectangular_grids():
    from lumen_studio.comparison import PosTextModulator
    torch.manual_seed(55)
    original=PosTextModulator(8,16)
    with torch.no_grad():original.out.weight.normal_()
    null=PosTextModulator(8,16,shuffle_positions=True)
    null.load_state_dict(original.state_dict())
    h=torch.ones(2,8,1,3,5)
    caption=torch.randn(2,4,16)
    aligned=original(h,caption)
    shuffled=null(h,caption)
    assert not torch.allclose(aligned,shuffled)
    torch.testing.assert_close(shuffled,torch.cat([null(h[i:i+1],caption[i:i+1]) for i in range(2)]))
    torch.testing.assert_close(aligned.sum((-2,-1)),shuffled.sum((-2,-1)))


def test_token_positions_break_order_symmetry_only_in_the_aligned_arm():
    from lumen_studio.comparison import PosTextModulator
    torch.manual_seed(451)
    aligned=PosTextModulator(8,16,token_order='aligned')
    null=PosTextModulator(8,16,token_order='constant')
    velocity=torch.randn(2,8,1,3,5)
    caption=torch.randn(2,4,16)
    assert torch.equal(aligned(velocity,caption),torch.zeros_like(velocity))
    aligned(velocity,caption).sum().backward()
    assert aligned.out.weight.grad.abs().sum()>0
    with torch.no_grad():aligned.out.weight.normal_(std=.15)
    null.load_state_dict(aligned.state_dict())
    permuted=caption[:,[0,3,2,1],:]
    torch.testing.assert_close(null(velocity,caption),null(velocity,permuted),atol=1e-6,rtol=1e-5)
    assert (aligned(velocity,caption)-aligned(velocity,permuted)).abs().max()>.001
    aligned.zero_grad()
    aligned(velocity,caption).square().mean().backward()
    assert all(layer.weight.grad.abs().sum()>0 for layer in (aligned.gate,aligned.query,aligned.key,aligned.value))


def test_located_score_separates_semantic_spill_and_unrelated_drift(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'research/paired-transfer'))
    from located_score import scene_values
    off = torch.zeros(1,2,1,1,4)
    mask = torch.tensor([1,1,0,0]).reshape(1,1,1,1,4)
    diffuse = off.clone()
    diffuse[:,0] = 1
    target = diffuse * mask
    target[...,2] = .125 * diffuse[...,2]  # Genuine downstream propagation.
    def value(on):
        return scene_values(off,target,on,diffuse,mask)[0].item()
    assert value(target)==1 and value(off)==0
    sham=target.clone()
    sham[:,0,0,0,2:]+=torch.tensor([1.,-1.])
    assert value(sham)==0
    sham=target.clone()
    sham[:,0,0,0,:2]+=torch.tensor([1.,-1.])
    assert value(sham)==0
    drift=target.clone()
    drift[:,1]=3
    assert .9 < value(drift) < .92


def test_caption_input_is_zero_initialized_trainable_masked_and_reloadable(monkeypatch,tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'research/paired-transfer'))
    from toy import runtime, scenes, VARIATION
    from lumen_studio.particles import ParticleAdapter
    rt=runtime(73,'cpu')
    x,text,_,_=scenes(74,2,rt.device)
    base=rt.predict(x,400.,text)
    model=ParticleAdapter(rt.transformer,winner=True,generator_variant='caption-input')
    rt.mixer.add(VARIATION,model)
    with rt.mixer.scales({VARIATION:1.}):
        on=rt.predict(x,400.,text)
        torch.testing.assert_close(on,base,atol=0,rtol=0)
        on.square().mean().backward()
        assert model.caption_residual.out.weight.grad.norm()>0
        with torch.no_grad():
            model.caption_residual.out.weight.normal_(std=.3)
        model.zero_grad()
        changed=rt.predict(x,400.,text)
        assert not torch.equal(changed,base)
        changed.square().mean().backward()
        assert model.caption_residual.hidden.weight.grad.norm()>0
        mask=torch.tensor([[1,1,0,0],[0,0,0,0]],dtype=torch.bool)
        first=model.caption_residual(text,mask)
        assert not first[~mask].any()
        masked=text.clone()
        masked[~mask]+=40
        torch.testing.assert_close(first,model.caption_residual(masked,mask))
    torch.testing.assert_close(rt.predict(x,400.,text),base,atol=0,rtol=0)
    rt.mixer.close()
    raw=tmp_path/'caption.safetensors'
    model.export(raw,model_identity=rt.identity,normalization={'scale':1.},manifest_hash='c'*64,step=1)
    loaded=ParticleAdapter.for_export(rt.transformer,raw)
    loaded.load_export(raw,model_identity=rt.identity)
    torch.testing.assert_close(loaded.caption_residual(text),model.caption_residual(text))


def test_dual_field_uses_live_editor_and_gate_with_an_exact_neutral_off_path(monkeypatch,tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'research/paired-transfer'))
    from toy import runtime,scenes,VARIATION
    from lumen_studio.particles import ParticleAdapter
    rt=runtime(701,'cpu')
    x,text,_,_=scenes(702,3,rt.device)
    original=rt.predict(x,650.,text)
    torch.manual_seed(56)
    adapter=ParticleAdapter(rt.transformer,winner=True,generator_variant='dual-spatial')
    rt.mixer.add(VARIATION,adapter)
    assert len(rt.mixer.handles)==1
    with rt.mixer.scales({VARIATION:1.}):
        field=rt.predict(x,650.,text)
        assert not torch.equal(field,original)
        field.square().mean().backward()
        assert all(layer.weight.grad.norm()>0 for layer in (adapter.field_blend.edit[-1],adapter.field_blend.mask[-1],adapter.branches[0].up))
    torch.testing.assert_close(original,rt.predict(x,650.,text),rtol=0,atol=0)
    rt.mixer.close()
    caption=text.to(rt.dtype)
    edit,mask=adapter.field_blend(caption,adapter.branches[0],adapter.particles)
    edited=rt.predict(x,650.,(caption.float()+edit).to(caption.dtype))
    expected=(original+mask*(edited-original)).to(rt.dtype).float()
    torch.testing.assert_close(field,expected,rtol=0,atol=0)
    with torch.no_grad():
        adapter.field_blend.mask[-1].weight.normal_()
        adapter.branches[0].up.weight.normal_(std=.1)
    raw=tmp_path/'blend.safetensors'
    adapter.export(raw,model_identity=rt.identity,normalization={'scale':1.},manifest_hash='e'*64,step=2)
    reloaded=ParticleAdapter.for_export(rt.transformer,raw)
    reloaded.load_export(raw,model_identity=rt.identity)
    same_edit,mask=reloaded.field_blend(text,reloaded.branches[0],reloaded.particles)
    same_edit.square().mean().backward()
    assert reloaded.particles.grad.norm()>0 and mask.flatten(1).std(1).min()>0
    control=ParticleAdapter(rt.transformer,winner=True,generator_variant='dual-global')
    control.load_state_dict(adapter.state_dict())
    control_edit,global_mask=control.field_blend(text,control.branches[0],control.particles)
    torch.testing.assert_close(same_edit,control_edit)
    assert global_mask.shape==(len(x),1,1,1,1)


def test_bilinear_pair_critic_can_rotate_gradient_and_preserves_exact_reference_zero():
    from lumen_studio.comparison import PairedFormCritic
    torch.manual_seed(703)
    candidate,reference,neutral=torch.randn(3,3,8,4,4)
    changed=reference.roll(2,dims=-1)
    def gradient(critic,ref):
        x=candidate.clone().requires_grad_()
        condition=torch.cat((ref.flatten(1),neutral.flatten(1)),1)
        zero=critic(torch.zeros_like(x),condition)
        assert zero.abs().max()<1e-6
        return torch.autograd.grad(critic(x-ref,condition).sum(),x)[0]
    base=PairedFormCritic(8,1.,spectral_norm=True)
    aligned=PairedFormCritic(8,1.,spectral_norm=True,reference_head='aligned')
    mismatch=PairedFormCritic(8,1.,spectral_norm=True,reference_head='shuffled')
    for model in (base,aligned):
        with torch.no_grad():
            for _ in range(5):
                model(candidate-reference,torch.cat((reference.flatten(1),neutral.flatten(1)),1))
        model.eval()
    mismatch.load_state_dict(aligned.state_dict())
    mismatch.eval()
    torch.testing.assert_close(gradient(base,reference),gradient(base,changed),rtol=1e-5,atol=1e-7)
    ga=gradient(aligned,reference)
    assert (ga-gradient(aligned,changed)).abs().max()>1e-5
    assert (ga-gradient(mismatch,reference)).abs().max()>1e-5
    cond=torch.cat((reference.flatten(1),neutral.flatten(1)),1)
    aligned(candidate-reference,cond).square().mean().backward()
    assert aligned.reference_projection.weight_orig.grad.norm()>0


def test_shared_displacement_keeps_neutral_precision_through_normal_prediction(monkeypatch,tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'research/paired-transfer'))
    from toy import runtime,scenes,VARIATION
    from lumen_studio.particles import ParticleAdapter
    rt=runtime(27411,'cpu')
    x,caption,_,_=scenes(27412,3,rt.device)
    with torch.no_grad():base=rt.predict(x,650.,caption)
    model=ParticleAdapter(rt.transformer,winner=True,generator_variant='shared-disp-g')
    rt.mixer.add(VARIATION,model)
    with rt.mixer.scales({VARIATION:1.}):
        startup=rt.predict(x,650.,caption)
        torch.testing.assert_close(startup,base,atol=0,rtol=0)
        startup.square().mean().backward()
        assert model.field_blend.displacement.grad.norm()>0 and model.branches[0].up.weight.grad.norm()>0
    with torch.no_grad():
        model.field_blend.displacement.normal_(std=.8)
        model.field_blend.mask[-1].weight.normal_(std=.2)
        model.field_blend.gate[-1].weight.normal_(std=.2)
        edit,mask=model.field_blend(caption,model.branches[0],model.particles)
        edited=rt.predict(x,650.,caption+.75*edit)
        desired=(base+mask*(edited-base)).to(rt.dtype).float()
        with rt.mixer.scales({VARIATION:.75}):
            on=rt.predict(x,650.,caption)
        torch.testing.assert_close(on,desired,rtol=0,atol=0)
        rounded=rt.predict(x,650.,caption.to(rt.dtype).float()+.75*edit)
        assert not torch.equal(edited,rounded)
        torch.testing.assert_close(rt.predict(x,650.,caption),base,rtol=0,atol=0)
        raw=tmp_path/'shared.safetensors'
        model.export(raw,model_identity=rt.identity,normalization={'scale':1.},manifest_hash='f'*64,step=1)
        saved=ParticleAdapter.for_export(rt.transformer,raw)
        saved.load_export(raw,model_identity=rt.identity)
        torch.testing.assert_close(saved.field_blend.displacement,model.field_blend.displacement)
    rt.mixer.close()


def test_unrelated_caption_control_works_in_singleton_forwards():
    from lumen_studio.shared_displacement import SharedCaptionDisplacement
    torch.manual_seed(27601)
    model=SharedCaptionDisplacement(donor=True)
    model.donors.normal_()
    neutral=torch.randn(8,4,16)
    joined=model.conditioner(neutral)
    torch.testing.assert_close(joined,torch.cat([model.conditioner(t[None]) for t in neutral]))
    assert not (joined==neutral).flatten(1).all(1).any()
    assert torch.unique(joined.flatten(1),dim=0).shape[0]>1


def test_token_basis_order_geometry_and_fixed_mean():
    from lumen_studio.comparison import TokenBasisFieldBlend
    torch.manual_seed(28501)
    model=TokenBasisFieldBlend(fixed_mean=False)
    text=torch.randn(3,4,16)
    mask=model.mask_for(text,3,5)
    assert mask.shape==(3,1,1,3,5) and (mask>0).all() and (mask<2).all()
    coefficients=model.coefficients(model.token(text).flatten(1))
    for iy,y in enumerate((-1.,0.,1.)):
        for ix,x in enumerate((-1.,-.5,0.,.5,1.)):
            expected=2*(coefficients@torch.tensor([1.,y,x,y*x])).sigmoid()
            torch.testing.assert_close(mask[:,0,0,iy,ix],expected)
    assert (mask-model.mask_for(text[:,[0,3,2,1]],3,5)).abs().max()>1e-3
    (mask*torch.randn_like(mask)).sum().backward()
    trainables=list(model.token.parameters())+list(model.coefficients.parameters())
    assert sum(p.numel() for p in trainables)==268 and all(p.grad.norm()>0 for p in trainables)
    null=TokenBasisFieldBlend(fixed_mean=True)
    null.load_state_dict(model.state_dict())
    null.mean_caption.copy_(text.mean(0,keepdim=True))
    torch.testing.assert_close(null.mask_for(text,3,5),null.mask_for(text.flip(0),3,5))
