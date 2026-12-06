"""Run one independently fitted effect/recipe/seed of the three-effect transfer benchmark."""
import argparse
import math
from dataclasses import dataclass, replace
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import torch

from toy import (COSMOS, UNET, GAINS, VARIATION, atomic_json, measure, open_training,
                 runtime, scene_scores, scenes, training_cache, trajectory, V2)

EFFECTS = ("constant", "context", "quadrant")
MIXED_FIELDS = {"caption-shear-25": .25, "caption-shear-75": .75}
FIELD_EFFECTS = ("field-bias", "field-shear")
CURVED_FIELDS = ("field-saturating", "field-magnitude")
GATED_SHEAR = "field-two-channel-product"
ALL_CURVED_FIELDS = (*CURVED_FIELDS, GATED_SHEAR)
CAPTION_LAYOUTS = ("caption-last", "caption-salient", "caption-spread")
from lumen_studio.edit_coordinate_critic import MODES as EDIT_CRITICS, WEIGHTED_SCALARS
import response_units

SCALAR_GAIN = "caption-scalar-gain"
from lumen_studio.shared_displacement import CYCLE28_READOUTS, FIELD_RESIDUALS

SCALAR_TRIALS = (SCALAR_GAIN, *WEIGHTED_SCALARS, *FIELD_RESIDUALS)
CROSSED = ("projection-with-quadratic", "caption-with-paired")
MASK_FREE = ("qkvo-native-noise", "qkvo-fixed-low")
# Median training-field RMS of the six original units-noise-only development fits.
FIXED_LOW = (0.031669738990386324 + 0.032823316979519256) / 2
RECIPES = ("baseline", "spatial", "stabilized", "shuffle", "scale", "router", "edit", "time", "time-shuffle", "sequence", "pos-seq", "oracle-l2", "pos-txt-attn", "pos-txt-shuf", "pos-txt-oracle", "pos-tok-mod", "pos-tok-null", "pos-tok-oracle", "caption-input", "dual-spatial", "dual-global", "dual-oracle", "dual-bilinear", "dual-bilinear-null", "dual-precast", "shared-disp-g", "shared-disp-donor", "shared-bilinear", "shared-bilinear-null", "shared-disp-oracle", "shared-relation", "shared-relation-null", *EDIT_CRITICS, *response_units.ARMS, *MASK_FREE, *CROSSED, *SCALAR_TRIALS, *CYCLE28_READOUTS)

def layout_shift(tokens,shift,effect):
    """Place the same teacher-only semantic edit in a different part of the neutral caption."""
    direction = shift[:,0:1]
    if effect == "caption-spread":
        return direction.expand_as(tokens).contiguous() / math.sqrt(tokens.shape[1])
    if effect == "caption-last":
        slots = torch.full((len(tokens),),tokens.shape[1]-1,device=tokens.device,dtype=torch.long)
    elif effect == "caption-salient":
        slots = tokens[:,:,7].argmax(dim=1)
    else:
        raise ValueError("Unknown caption layout")
    result = torch.zeros_like(tokens)
    result[torch.arange(len(tokens),device=tokens.device),slots] = direction[:,0]
    return result


def layout_record(data, count):
    shift=data.shift[:count].detach().float().cpu().contiguous()
    affected=shift.square().sum(dim=-1)>0
    return dict(sha256=hashlib.sha256(shift.numpy().tobytes()).hexdigest(),
                scenes=len(shift),changed_at_each_token=affected.sum(dim=0).tolist(),
                minimum_tokens=int(affected.sum(dim=1).min()),maximum_tokens=int(affected.sum(dim=1).max()))


@dataclass
class Scenes:
    x: torch.Tensor
    tokens: torch.Tensor
    group: torch.Tensor
    mask: torch.Tensor
    gate: torch.Tensor
    shift: torch.Tensor
    field_effect: str | None = None
    shear_scale: float | None = None
    curve: tuple[float, float, float] | None = None

    @classmethod
    def make(cls, seed, count, device, effect):
        x, tokens, positive, group = scenes(seed, count, device)
        if effect == "context":
            # Magnitude depends only on unedited coordinates of a neutral context token.
            gate = .35 + 1.3 * torch.sigmoid(2 * (tokens[:, 1, :4].norm(dim=1) - 1.9))
        else:
            gate = torch.ones(count, device=device)
        mask = torch.ones_like(x[:, :1])
        if effect == "quadrant":
            coords = torch.arange(4, device=device) // 2
            top = (tokens[:, 1, 4] > 0).long()
            left = (tokens[:, 1, 5] > 0).long()
            mask = ((coords[None, :, None] == top[:, None, None]) &
                    (coords[None, None, :] == left[:, None, None]))[:, None, None].to(x.dtype)
        shift=positive-tokens
        if effect in CAPTION_LAYOUTS:
            shift=layout_shift(tokens,shift,effect)
        return cls(x,tokens,group,mask,gate,shift,effect if effect in (*FIELD_EFFECTS,*MIXED_FIELDS,*ALL_CURVED_FIELDS) else None)

    @property
    def teacher_tokens(self):
        return self.tokens if self.field_effect else self.tokens + self.shift

    def predictor(self, rt, dose, scale, indices=slice(None)):
        neutral = self.tokens[indices]
        if self.field_effect in MIXED_FIELDS:
            if self.shear_scale is None:
                raise ValueError("The mixed teacher requires a scale measured on the exposed training rows")
            weight = MIXED_FIELDS[self.field_effect]
            edited = neutral.float() + dose * self.shift[indices]
            def composite(x, t, _):
                base = rt.predict(x, t, neutral)
                conditioned = rt.predict(x, t, edited)
                change = (conditioned.float()-base.float()) * (1.-weight)
                change[:,0] += weight * dose * self.shear_scale * base[:,1].float()
                return (base.float() + scale*change).to(base.dtype)
            return composite
        if self.field_effect:
            def transformed_field(x, t, _):
                base = rt.predict(x, t, neutral)
                transformed = base.float().clone()
                # The two teachers share the destination channel. The shear also
                # depends on the unedited response at the same latent position.
                if self.field_effect in ALL_CURVED_FIELDS:
                    if self.curve is None:
                        raise ValueError("Nonlinear fields require the measured neutral-channel scale")
                    center, spread, mean_square = self.curve
                    source = torch.tanh(2 * (base[:, 1].float() - center) / spread)
                    if self.field_effect == "field-magnitude":
                        source = source.square() - mean_square
                    elif self.field_effect == GATED_SHEAR:
                        source = source * base[:, 2].float().tanh()
                else:
                    source = 1.0 if self.field_effect == "field-bias" else base[:, 1].float()
                transformed[:, 0] += dose * scale * source
                return transformed.to(base.dtype)
            return transformed_field
        edited = neutral + dose * self.gate[indices,None,None] * self.shift[indices]
        coefficient = self.mask[indices] * scale
        def field(x, t, _):
            base = rt.predict(x, t, neutral)
            full = rt.predict(x, t, edited)
            return (base.float() + coefficient * (full.float() - base.float())).to(base.dtype)
        return field

    def panel(self, rt, scale):
        with rt.mixer.scales({}):
            _, off = trajectory(rt,self.x,self.tokens)
            _, half = trajectory(rt,self.x,self.tokens,predict=self.predictor(rt,.5,scale))
            _, full = trajectory(rt,self.x,self.tokens,predict=self.predictor(rt,1.,scale))
        for expected in (half, full):
            torch.testing.assert_close(scene_scores(off,expected,expected)[0],torch.ones(len(off),device=off.device,dtype=torch.double))
            assert torch.all(scene_scores(off,expected,off)[0] == 0)
        return self.x,self.tokens,self.group,off,half,full


def rms(delta):
    return delta.double().square().mean().sqrt().item()


def response_diagnostics(off, target, output, mask):
    """Separate direction, amplitude and localization at the chosen dose after evaluation."""
    desired = (target - off).double()
    actual = (output - off).double()
    intended_energy = desired.flatten(1).square().sum(1)
    produced_energy = actual.flatten(1).square().sum(1)
    dot = (desired * actual).flatten(1).sum(1)
    assert torch.all(intended_energy > 1e-8)
    cosine = dot / (intended_energy * produced_energy).sqrt().clamp_min(1e-12)
    norm_ratio = (produced_energy / intended_energy).sqrt()
    # Positive per-scene rescaling makes projected gain one when dot > 0.
    # At that optimum the original collateral-match term equals cosine squared.
    optimum = torch.where(dot > 0, 90 + 10*cosine.square(), 0.)
    return dict(mean_cosine=cosine.mean().item(),
                median_projected_gain=(dot / intended_energy).median().item(),
                median_norm_ratio=norm_ratio.median().item(),
                norm_ratio_std=norm_ratio.std(unbiased=False).item(),
                norm_ratio_cv=(norm_ratio.std(unbiased=False) / norm_ratio.mean().clamp_min(1e-12)).item(),
                per_scene_oracle_gain_score=optimum.mean().item(),
                nonpositive_fraction=(dot <= 0).double().mean().item(),
                target_energy_in_region=((mask * desired.square()).flatten(1).sum(1) / intended_energy).mean().item(),
                output_energy_in_region=((mask * actual.square()).flatten(1).sum(1) /
                                         produced_energy.clamp_min(1e-12)).mean().item())


def train_l2_diagnostic(rt, owner, cache, seed, steps):
    """Fit only the same initialized adapter on training fields to probe achievable performance."""
    rows = [cache[i] for i in range(len(cache))]
    inputs, context, target = (torch.cat([r[key] for r in rows]).to(rt.device)
                               for key in ('latent', 'embedding', 'positive'))
    timesteps = torch.tensor([r['timestep'] for r in rows], device=rt.device)
    generator = torch.Generator().manual_seed(seed + 718)
    optimizer = torch.optim.AdamW(owner.adapter.parameters(), lr=.001)
    values = []
    with rt.mixer.scales({VARIATION: 1.}):
        for step in range(steps):
            if step % (len(rows)//2) == 0:
                order = torch.randperm(len(rows), generator=generator).to(rt.device)
            offset = (2*step) % len(rows)
            ix = order[offset:offset+2]
            prediction = rt.predict(inputs[ix], timesteps[ix], context[ix])
            loss = (prediction.float() - target[ix].float()).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite supervised diagnostic loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step % 64 == 0 or step + 1 == steps:
                values.append([step + 1, loss.item()])
                print('oracle step', step + 1, 'training field MSE', values[-1][1], flush=True)
    return values


@torch.no_grad()
def bind_mixed_teacher(rt, train, *other_panels):
    if train.field_effect not in MIXED_FIELDS or any(d.field_effect!=train.field_effect for d in other_panels):
        raise ValueError("Expected one common mixed teacher")
    neutral=train.tokens[:16]
    states,_=trajectory(rt,train.x[:16],neutral)
    cap_energy,shear_energy=0.,0.
    for t,(latent,base) in zip(rt.teacher_times,states,strict=True):
        conditioned=rt.predict(latent,t,neutral+train.shift[:16])
        cap_energy+=(conditioned.double()-base.double()).square().sum().item()
        shear_energy+=base[:,1].double().square().sum().item()
    if min(cap_energy,shear_energy)<=0:
        raise ValueError("Both components must have measurable training velocity")
    multiplier=math.sqrt(cap_energy/shear_energy)
    receipt=dict(weight=MIXED_FIELDS[train.field_effect],shear_scale=multiplier,caption_energy=cap_energy,
                 shear_energy=shear_energy,training_scenes=16,neutral_timesteps=len(states))
    return tuple(replace(d,shear_scale=multiplier) for d in (train,*other_panels)),receipt


@torch.no_grad()
def bind_curved_teacher(rt, train, *other_panels):
    if train.field_effect not in ALL_CURVED_FIELDS or any(p.field_effect != train.field_effect for p in other_panels):
        raise ValueError("Expected the same curved field operator on each panel")
    states, _ = trajectory(rt, train.x[:16], train.tokens[:16])
    if len(states) != 10:
        raise ValueError("Expected ten neutral denoising steps")
    values = torch.cat([field[:, 1].double().flatten() for _, field in states])
    center = values.mean().item()
    spread = values.std(unbiased=False).item()
    if not math.isfinite(spread) or spread <= 0:
        raise ValueError("The frozen channel needs measurable variation on the training scenes")
    saturated = torch.tanh(2 * (values - center) / spread)
    mean_square = saturated.square().mean().item()
    params = (center, spread, mean_square)
    record = dict(effect=train.field_effect, source_channel=1, destination_channel=0, center=center,
                  spread=spread, mean_square=mean_square, neutral_values=values.numel(),
                  training_scenes=16, neutral_timesteps=10)
    if train.field_effect == GATED_SHEAR:
        record["gate_channel"] = 2
    return [replace(panel, curve=params) for panel in (train, *other_panels)], record


@torch.no_grad()
def train_scale(rt, data, effect):
    # Match teacher endpoint RMS to the constant edit on training scenes only.
    _, off = trajectory(rt,data.x,data.tokens)
    _, reference = trajectory(rt,data.x,data.tokens+data.shift)
    desired = rms(reference-off)
    scale = 1.
    for _ in range(5):
        _, end = trajectory(rt,data.x,data.tokens,predict=data.predictor(rt,1.,scale))
        actual = rms(end-off)
        if abs(actual/desired-1)<.025:
            return scale,desired,actual
        if actual == 0:
            raise ValueError(f"Teacher has no measurable response for {effect}")
        scale *= desired / actual
    raise ValueError(f"Unmatched training effect energy for {effect}: {actual} vs {desired}")


def run(recipe,effect,seed,dest,device,steps,extended=False,located=False,*,observe_ticks=(),generator_rate_factor=None,backbone=COSMOS,training_scenes=64,trajectory_schedule="legacy4",fit_seed=None):
    start=time.monotonic()
    if training_scenes not in (16, 64) or (training_scenes == 16 and recipe not in ("baseline", *SCALAR_TRIALS, *CYCLE28_READOUTS)):
        raise ValueError("The small-teacher comparison requires a registered base or scalar recipe")
    if backbone == UNET and recipe not in ("baseline", response_units.NOISE, *SCALAR_TRIALS, *CYCLE28_READOUTS):
        raise ValueError("Use a registered recipe on the U-Net backbone")
    rt=runtime(seed,device,backbone,trajectory_schedule=trajectory_schedule)
    rt.identity=dict(rt.identity,protocol="multi-effect-v1")
    if recipe=="shared-disp-donor":
        # Independent placebo captions only; no additional teacher observations.
        _,rt.toy_neutral_donors,_,_=scenes(seed+910000,64,rt.device)
    train,cal,test=(Scenes.make(seed+offset,n,rt.device,effect) for offset,n in ((10000,64),(20000,64),(30000,128)))
    mixed_receipt=None
    if effect in MIXED_FIELDS:
        if training_scenes!=16 or trajectory_schedule!="studio10":
            raise ValueError("Mixed teachers require the sixteen-scene ten-step trajectory")
        (train,cal,test),mixed_receipt=bind_mixed_teacher(rt,train,cal,test)
    curved_receipt=None
    if effect in ALL_CURVED_FIELDS:
        if training_scenes!=16 or trajectory_schedule!="studio10":
            raise ValueError("Curved fields require the sixteen-scene ten-step trajectory")
        (train,cal,test),curved_receipt=bind_curved_teacher(rt,train,cal,test)
    scale,reference,actual=train_scale(rt,train,effect)
    # Materialize both held-out target panels before the first optimizer step.
    calibration,test_panel=cal.panel(rt,scale),test.panel(rt,scale)
    if located:
        import located_score
        if not extended or recipe not in ("baseline", "pos-seq", "caption-input", "pos-tok-mod", "dual-spatial", "dual-global", "dual-oracle", "dual-bilinear", "dual-bilinear-null", "dual-precast", "shared-disp-g", "shared-disp-donor", "shared-bilinear", "shared-bilinear-null", "shared-disp-oracle", "shared-relation", "shared-relation-null", *EDIT_CRITICS, *response_units.ARMS, *MASK_FREE, *CROSSED, *SCALAR_TRIALS, *CYCLE28_READOUTS):
            raise ValueError("Located trials require the extended dial and a declared experimental arm")
        references = (located_score.references(rt,cal,scale,calibration),
                      located_score.references(rt,test,scale,test_panel))
    set_hash=hashlib.sha256()
    for data in (train,cal,test):
        for v in (data.x,data.tokens,data.mask,data.gate):
            set_hash.update(v.cpu().numpy().tobytes())
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        cache,_,_=training_cache(root/'teachers',rt,seed+10000,teacher_id=effect,
            scene_batch=(train.x,train.tokens,train.teacher_tokens,train.group),
            teacher_field=train.predictor(rt,1.,scale))
        selection = None
        if training_scenes == 16:
            from teacher_subset import select_teachers
            cache, selection = select_teachers(cache, root/"selected-teachers", training_scenes, train.group)
        if recipe in (*SCALAR_TRIALS,'shared-disp-g','shared-bilinear','shared-bilinear-null','shared-disp-oracle','shared-relation','shared-relation-null',*EDIT_CRITICS, *response_units.ARMS):
            cache.max_shards = len(cache.index['shards'])
        def admit(request):
            if request["cache_fingerprint"]!=cache.index["fingerprint"] or request["model_identity"]!=rt.identity:
                return False
            with torch.no_grad(),rt.mixer.scales({}):
                last = training_scenes - 1
                for i in (0, 19 * last // 63, last):
                    rows_per_scene = cache.index["shards"][i]["count"]
                    row=cache[i*rows_per_scene+3]
                    x=row["latent"].to(rt.device)
                    ix=slice(i,i+1)
                    reobs=train.predictor(rt,1.,scale,ix)(x,row["timestep"],None)
                    torch.testing.assert_close(reobs.cpu(),row["positive"],rtol=.03,atol=.035)
                    torch.testing.assert_close(rt.predict(x,row["timestep"],train.tokens[ix]).cpu(),
                                               row["neutral"],rtol=.03,atol=.035)
            return True
        supervised = recipe in ('oracle-l2', 'pos-txt-oracle', 'pos-tok-oracle', 'dual-oracle','shared-disp-oracle')
        trial = {'edit':'baseline','oracle-l2':'baseline','pos-txt-oracle':'pos-txt-attn','pos-tok-oracle':'pos-tok-mod','dual-oracle':'dual-spatial','shared-disp-oracle':'shared-disp-g'}.get(recipe, recipe)
        units = None
        sigma, response_scale = .15, 1.
        if recipe in MASK_FREE:
            trial = "baseline"
            training_rms = response_units.train_rms(cache)
            sigma = training_rms if recipe == "qkvo-native-noise" else FIXED_LOW
        if recipe in (*CROSSED, *SCALAR_TRIALS):
            sigma = response_units.train_rms(cache)
        if recipe in response_units.ARMS:
            units = response_units.settings(recipe, response_units.train_rms(cache))
            trial, sigma, response_scale = units["critic"], units["sigma"], units["response_scale"]
        factor = 1 if generator_rate_factor is None else generator_rate_factor
        if factor not in (1, 2, 4):
            raise ValueError("Expected a declared generator learning-rate factor")
        owner=open_training(rt,cache,root/'fit',VARIATION,mode='fresh',cohort_id="multieffect-transfer",
               architecture=V2,paired_spectral_norm=True,pair_width=128,pair_coordinates='edit' if recipe=='edit' else 'absolute',
               pair_trial=trial,sigma=sigma,seed=seed if fit_seed is None else fit_seed,preset='unified_v17',batch_size=2,response_scale=response_scale,
               total_steps=max(1024,steps),lr=.00075*factor,d_lr_mult=12./factor,prior_lr_mult=40./factor,ema_decay=None,native_admission=admit)
        native_readout = None
        if recipe in (*CYCLE28_READOUTS, "baseline") and effect in ALL_CURVED_FIELDS:
            from lumen_studio.comparison import PairedFormCritic, WinnerBranch
            from lumen_studio_scoped.training import state_sha
            def check_profile():
                geometry = owner.options["geometry"]
                if (geometry["critic"] != "paired-form-mlp" or not geometry["spectral_norm"]
                        or owner.game.sigma != .15 or owner.game.response_scale != 1.
                        or not isinstance(owner.game.critic, PairedFormCritic)
                        or sum(hasattr(m, "weight_orig") for m in owner.game.critic.modules()) != 3
                        or not owner.adapter.branches or not all(isinstance(b, WinnerBranch) for b in owner.adapter.branches)
                        or tuple(owner.adapter.particles.shape) != (256, 4) or owner.adapter.field_blend is not None):
                    raise ValueError("The experimental study must preserve the released G and normalized paired critic")
            check_profile()
            with torch.no_grad(), rt.mixer.scales({}):
                off = rt.predict(train.x[:2], rt.teacher_times[0], train.tokens[:2])
            with torch.no_grad(), rt.mixer.scales({VARIATION: 1.}):
                fresh_on = rt.predict(train.x[:2], rt.teacher_times[0], train.tokens[:2])
            if not torch.equal(fresh_on, off):
                raise ValueError("Fresh gain-one readout changed a native field")
            native_readout = dict(common_G=state_sha({k:v for k,v in owner.adapter.state_dict().items()
                                  if not k.startswith("neutral_field.")}), critic=state_sha(owner.game.critic.state_dict()),
                                  fresh_native_field=state_sha({"field":off}), fresh_exact=True,
                                  projection_names=list(owner.adapter.names), extra_parameters=sum(
                                  v.numel() for k,v in owner.adapter.named_parameters() if k.startswith("neutral_field.")))
        observer=None
        if observe_ticks:
            from stock_loss_paths import LossPathObserver
            observer=LossPathObserver(owner.game,owner.adapter,observe_ticks)
        units_trace = None
        try:
            if generator_rate_factor is not None:
                from lumen_studio.study.training import resolve_rates
                actual_rates = resolve_rates(owner.game, dict(g=.00075*factor, d=.009, particle=.03))
            factor_initial = None
            if recipe in (*CROSSED, *SCALAR_TRIALS, "qkvo-native-noise", "units-noise-only"):
                from lumen_studio_scoped.training import state_sha
                factor_initial = dict(generator=state_sha(owner.adapter.state_dict()),
                                      critic=state_sha(owner.game.critic.state_dict()),
                                      spatial_mask=owner.adapter.field_blend is not None and recipe not in SCALAR_TRIALS)
            if recipe in SCALAR_TRIALS and (owner.adapter.field_blend.mask is not None
                    or owner.adapter.field_blend.mask_for(train.tokens).ndim != 0):
                raise ValueError("Scalar generator constructed a spatial map")
            if recipe in MASK_FREE and (not owner.adapter.names or owner.adapter.field_blend is not None
                    or owner.options["geometry"]["critic"] != "paired-form-mlp"):
                raise ValueError("Expected the shipped projection adapter and paired MLP critic")
            if units is not None:
                units["equivalence"] = response_units.check_units(owner.game, cache, units)
                units_trace = response_units.UpdateTrace(owner.game)
            if supervised:
                oracle_trace = train_l2_diagnostic(rt, owner, cache, seed, steps)
            else:
                for tick in range(1,steps+1):
                    try:
                        metrics=owner.update()
                    except FloatingPointError as error:
                        if units is None:
                            raise
                        record = dict(recipe=recipe, effect=effect, seed=seed, backbone=backbone, failed_update=tick,
                                      completed_steps=owner.game.completed_steps, reason=str(error),
                                      response_units=units, trace=units_trace.rows, generator_rate_factor=factor)
                        atomic_json(dest.with_suffix(".diverged.json"), record)
                        print("diverged", recipe, effect, seed, tick, str(error), flush=True)
                        return
                    if units_trace is not None:units_trace.finish(metrics)
                    if observer is not None:observer.finish_step(tick)
                    if not all(torch.isfinite(torch.as_tensor(metrics[k])).item() for k in ('g_loss','d_loss')):
                        if recipe in (*MASK_FREE, *CROSSED, *SCALAR_TRIALS, *CYCLE28_READOUTS, "baseline", "units-noise-only"):
                            raise FloatingPointError(f'Non-finite adversarial update at step {tick}')
                        raise ValueError(f'Non-finite adversarial update at step {tick}')
                    if tick%64==0: print('step',tick,'d_loss',metrics['d_loss'],flush=True)
            off_exact = None
            if recipe in (*FIELD_RESIDUALS, *CYCLE28_READOUTS) or (recipe == "baseline" and effect in ALL_CURVED_FIELDS):
                with torch.no_grad(), rt.mixer.scales({VARIATION: 0.}):
                    _, after_off = trajectory(rt, test.x, test.tokens)
                off_exact = torch.equal(after_off, test_panel[3])
                if not off_exact:
                    raise ValueError("Zero gain failed to reproduce the frozen held-out trajectory")
            predictions={}
            gains = (*GAINS,6.,7.,8.,9.,10.) if extended else GAINS
            curve=[measure(rt,calibration,a,predictions) for a in gains]
            legacy_curve = curve
            if located:
                curve = [located_score.measure(rt,calibration,references[0],cal.mask,g,predictions) for g in gains]
            alpha=max(curve,key=lambda d:(d['score'],-d['strength']))['strength']
            cache_preds={}
            scored=measure(rt,test_panel,alpha,cache_preds)
            unit=measure(rt,test_panel,1.,cache_preds)
            if located:
                legacy_selected = scored
                legacy_alpha = max(legacy_curve,key=lambda d:(d['score'],-d['strength']))['strength']
                legacy_held = measure(rt,test_panel,legacy_alpha,cache_preds)
                scored = located_score.measure(rt,test_panel,references[1],test.mask,alpha,cache_preds)
                unit = located_score.measure(rt,test_panel,references[1],test.mask,1.,cache_preds)
            diagnostics = {
                label: response_diagnostics(test_panel[3], test_panel[target_idx], cache_preds[dose], test.mask)
                for label, target_idx, dose in (('half_selected', 4, alpha/2), ('selected', 5, alpha), ('unit', 5, 1.))
            }
            result=dict(protocol='quadrant-scale-ablation-v1' if extended else 'multi-effect-v1',seed=seed,effect=effect,recipe=recipe,steps=steps,backbone=backbone,
                        score=scored['score'],selected=scored,unit=unit,calibration=curve,diagnostics=diagnostics,
                        train_norm=dict(scale=scale,reference=reference,actual=actual),
                        data_sha256=set_hash.hexdigest(),geometry=owner.options['geometry'],actual_sigma=owner.game.sigma,seconds=time.monotonic()-start)
            if trajectory_schedule == "studio10":
                result["trajectory_schedule"] = trajectory_schedule
                result["teacher_timesteps"] = list(rt.teacher_times)
            if native_readout is not None:
                result["cycle28_readout_check"] = native_readout
            if off_exact is not None:
                result["off_bit_exact"] = off_exact
            if mixed_receipt is not None:
                result["mixed_teacher"]=mixed_receipt
            if curved_receipt is not None:
                result["curved_teacher"]=curved_receipt
            if effect in FIELD_EFFECTS:
                result["teacher_field_effect"] = dict(effect=effect, destination_channel=0,
                    source_channel=1 if effect=="field-shear" else None,
                    uses_neutral_caption=bool(torch.equal(train.teacher_tokens, train.tokens)),
                    spatially_uniform_operator=bool(train.mask.eq(1).all()))
            if effect in CAPTION_LAYOUTS:
                result["teacher_caption_layout"]={name:layout_record(panel,n) for name,panel,n in
                    (("exposed",train,training_scenes),("calibration",cal,len(cal.x)),("heldout",test,len(test.x)))}
            if fit_seed is not None:
                result["fit_seed"] = fit_seed
            if selection is not None:
                result["training_selection"] = selection
            if factor_initial is not None:
                result["factor_initial"] = factor_initial
            if recipe in MASK_FREE:
                result["mask_free"]=dict(projection_targets=owner.adapter.names,training_edit_rms=training_rms,
                                         sigma=owner.game.sigma,response_scale=owner.game.response_scale)
            if units_trace is not None:result['response_units'] = dict(units, trace=units_trace.rows)
            if generator_rate_factor is not None:
                result.update(generator_rate_factor=factor, observed_initial_rates=actual_rates)
            if observer is not None:result['loss_paths']=observer.rows
            result['training_method'] = 'supervised-diagnostic' if supervised else 'stock-unified_v17'
            result['schedule_horizon'] = owner.options['total_steps']
            if supervised:
                result['training_field_mse_trace'] = oracle_trace
            if located:
                from located_archive import publish, permutation_response
                result.update(protocol=located_score.PROTOCOL, legacy_at_v2_dial=legacy_selected,
                              legacy_at_v1_dial=legacy_held, legacy_calibration=legacy_curve)
                if effect == 'quadrant':
                    result['trained_permutation'] = permutation_response(rt,test,scale,alpha)
                    if recipe in ('shared-disp-g','shared-disp-donor','shared-bilinear','shared-bilinear-null','shared-disp-oracle','shared-relation','shared-relation-null',*EDIT_CRITICS, *response_units.ARMS):
                        from shared_displacement_probe import mask_swap
                        result['mask_swap'] = mask_swap(rt,test,test_panel,references[1],owner,scored,seed)
                    if recipe in ('dual-spatial','dual-bilinear','dual-bilinear-null','shared-disp-g','shared-bilinear','shared-bilinear-null','shared-relation','shared-relation-null',*EDIT_CRITICS, *response_units.ARMS):
                        from reference_gradient import probe
                        result['reference_gradient'] = probe(rt,owner,test,scale,seed)
                publish(owner,dest,result)
            else:
                atomic_json(dest,result)
            print('done',recipe,effect,seed,result['score'],flush=True)
        finally:
            if units_trace is not None:units_trace.close()
            if observer is not None:observer.close()
            owner.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--effect',choices=(*EFFECTS,*CAPTION_LAYOUTS,*FIELD_EFFECTS,*MIXED_FIELDS,*ALL_CURVED_FIELDS),required=True)
    p.add_argument('--recipe',choices=RECIPES,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--fit-seed',type=int)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=448)
    p.add_argument('--generator-rate-factor',type=int,choices=(1,2,4))
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--backbone',choices=(COSMOS,UNET),default=COSMOS)
    p.add_argument('--extended',action='store_true')
    p.add_argument('--located',action='store_true')
    p.add_argument("--training-scenes", type=int, choices=(16,64), default=64)
    p.add_argument("--trajectory-schedule", choices=("legacy4", "studio10"), default="legacy4")
    a=p.parse_args()
    if a.located:
        from located_archive import recover
        if recover(a.output, a.recipe, a.effect, a.seed, a.steps,generator_rate_factor=a.generator_rate_factor, backbone=a.backbone, training_scenes=a.training_scenes, trajectory_schedule=a.trajectory_schedule, fit_seed=a.fit_seed):
            raise SystemExit(0)
    try:
        run(a.recipe,a.effect,a.seed,a.output,a.device,a.steps,a.extended,a.located,generator_rate_factor=a.generator_rate_factor, backbone=a.backbone, training_scenes=a.training_scenes, trajectory_schedule=a.trajectory_schedule, fit_seed=a.fit_seed)
    except FloatingPointError as error:
        if a.recipe not in (*MASK_FREE, *CROSSED, *SCALAR_TRIALS, *CYCLE28_READOUTS, "baseline", "units-noise-only"):raise
        atomic_json(a.output.with_suffix(".diverged.json"),dict(reason=str(error),seed=a.seed,effect=a.effect,recipe=a.recipe,
                    generator_rate_factor=a.generator_rate_factor or 1, backbone=a.backbone, training_scenes=a.training_scenes, trajectory_schedule=a.trajectory_schedule, fit_seed=a.seed if a.fit_seed is None else a.fit_seed))

