"""Independent routed rank-8 branches, summed on the same linear input."""
import json
from pathlib import Path
from functools import partial

import torch
from torch import nn
from safetensors.torch import load_file, save_file

from particle_sliders import winning_formulation
from particle_sliders.routed_mixer import Branch, Mixer as RoutedMixer

from .comparison import ARCHITECTURES, V2, WinnerBranch, PosTextModulator, NeutralCaptionResidual, ToyFieldBlend
from .shared_displacement import CYCLE28_READOUTS, FIELD_RESIDUALS, NeutralFieldResidual, SharedCaptionDisplacement
from .contracts import canonical, digest, file_hash, normalized_strengths
from .checkpoint_validation import validated_tensor_state

FORMAT = "anima-turbo-routed-particles-v1"
ARCHITECTURE = dict(rank=8, particles=128, particle_dim=4, router_width=16, branch_width=48,
                    targets=["to_q", "to_k", "to_v", "to_out.0"])
V2_FORMAT = "anima-turbo-dperpos-particles-v1"
_winner = ARCHITECTURES[V2]
V2_ARCHITECTURE = dict(ARCHITECTURE, rank=_winner.rank, particles=_winner.particles,
                       branch_width=_winner.branch_width, alpha=8)
STABILIZED_FORMAT = "anima-turbo-cycle28-normalized-router-alpha16-v1"
STABILIZED_ARCHITECTURE = dict(V2_ARCHITECTURE, alpha=16, router_input_norm="layernorm-no-affine")
SCALE_FORMAT = "anima-turbo-cycle28-alpha16-v1"
ROUTER_FORMAT = "anima-turbo-cycle28-normalized-router-alpha8-v1"
SEQUENCE_FORMAT = "anima-turbo-cycle28-sequence-mean-router-v1"
POSITION_FORMAT = "anima-turbo-cycle28-position-sequence-router-v1"
TEXT_FORMAT = "anima-turbo-cycle28-spatial-caption-output-v1"
SHUFFLED_TEXT_FORMAT = "anima-turbo-cycle28-shuffled-spatial-caption-output-v1"
TOKEN_FORMAT = "anima-turbo-cycle28-spatial-token-gate-v1"
TOKEN_NULL_FORMAT = "anima-turbo-cycle28-constant-token-gate-v1"
CAPTION_FORMAT = "anima-turbo-cycle28-pos-seq-neutral-caption-input-v1"
DUAL_SPATIAL_FORMAT = "anima-toy-dual-field-spatial-v1"
DUAL_GLOBAL_FORMAT = "anima-toy-dual-field-global-v1"
SHARED_FORMAT = "anima-toy-shared-caption-precast-v1"
SCALAR_FORMAT = "anima-toy-shared-caption-scalar-v1"
DONOR_FORMAT = "anima-toy-shared-caption-precast-donor-v1"
PRECAST_FORMAT = "anima-toy-dual-mlp-precast-v1"
GENERATOR_FORMATS = {**{mode: "anima-toy-"+mode+"-v1" for mode in (*FIELD_RESIDUALS, *CYCLE28_READOUTS)}, "baseline":V2_FORMAT, "stabilized":STABILIZED_FORMAT, "shared-scalar":SCALAR_FORMAT,
                     "scale":SCALE_FORMAT, "router":ROUTER_FORMAT, "sequence":SEQUENCE_FORMAT, "pos-seq":POSITION_FORMAT,
                     "pos-txt-attn":TEXT_FORMAT, "pos-txt-shuf":SHUFFLED_TEXT_FORMAT,
                     "pos-tok-mod":TOKEN_FORMAT, "pos-tok-null":TOKEN_NULL_FORMAT, "caption-input":CAPTION_FORMAT,
                     "dual-spatial":DUAL_SPATIAL_FORMAT, "dual-global":DUAL_GLOBAL_FORMAT,
                     "dual-precast":PRECAST_FORMAT, "shared-disp-g":SHARED_FORMAT, "shared-disp-donor":DONOR_FORMAT}
GENERATOR_GEOMETRY = {**{GENERATOR_FORMATS[mode]: dict(V2_ARCHITECTURE, targets=[], field_blend=mode,
                           caption_tokens=4, edit_before_cast=True) for mode in FIELD_RESIDUALS},
                      **{GENERATOR_FORMATS[mode]: dict(V2_ARCHITECTURE, neutral_readout=mode) for mode in CYCLE28_READOUTS},
                      V2_FORMAT:V2_ARCHITECTURE, STABILIZED_FORMAT:STABILIZED_ARCHITECTURE,
                      SCALAR_FORMAT:dict(V2_ARCHITECTURE, targets=[], field_blend="shared-scalar", caption_tokens=4, edit_before_cast=True),
                      SCALE_FORMAT:dict(V2_ARCHITECTURE, alpha=16),
                      ROUTER_FORMAT:dict(V2_ARCHITECTURE, router_input_norm="layernorm-no-affine"),
                      SEQUENCE_FORMAT:dict(V2_ARCHITECTURE, router_sequence_mean=True),
                      POSITION_FORMAT:dict(V2_ARCHITECTURE, router_sequence_mean=True, position_code="fourier-index-4"),
                      TEXT_FORMAT:dict(V2_ARCHITECTURE, velocity_text_attention="aligned", attention_width=32),
                      SHUFFLED_TEXT_FORMAT:dict(V2_ARCHITECTURE, velocity_text_attention="shuffled", attention_width=32),
                      TOKEN_FORMAT:dict(V2_ARCHITECTURE, velocity_text_attention="aligned", attention_width=32, token_order="aligned"),
                      PRECAST_FORMAT:dict(V2_ARCHITECTURE, targets=[], field_blend="spatial", caption_tokens=4, field_size=4, edit_before_cast=True),
                      SHARED_FORMAT:dict(V2_ARCHITECTURE, targets=[], field_blend="shared", caption_tokens=4, field_size=4, edit_before_cast=True),
                      DONOR_FORMAT:dict(V2_ARCHITECTURE, targets=[], field_blend="shared-donor", caption_tokens=4, field_size=4, edit_before_cast=True),
                      DUAL_SPATIAL_FORMAT:dict(V2_ARCHITECTURE, targets=[], field_blend="spatial", caption_tokens=4, field_size=4),
                      DUAL_GLOBAL_FORMAT:dict(V2_ARCHITECTURE, targets=[], field_blend="global", caption_tokens=4, field_size=4),
                      CAPTION_FORMAT:dict(V2_ARCHITECTURE, router_sequence_mean=True, position_code="fourier-index-4", caption_residual_width=32),
                      TOKEN_NULL_FORMAT:dict(V2_ARCHITECTURE, velocity_text_attention="aligned", attention_width=32, token_order="constant")}
_STAMP = winning_formulation()
_SPEC = _STAMP.spec
if (ARCHITECTURE["rank"] != _SPEC["adapter_rank"] or ARCHITECTURE["particles"] != _SPEC["parts"]
        or ARCHITECTURE["particle_dim"] != _SPEC["particle_dim"]
        or ARCHITECTURE["router_width"] != _SPEC["router_width"]
        or ARCHITECTURE["branch_width"] != _SPEC["adapter_width"]):
    raise RuntimeError("Anima export architecture drifted from the gmix stamp")


class ParticleAdapter(nn.Module):
    def __init__(self, transformer, *, winner=False, stabilized=False, generator_variant="baseline"):
        super().__init__()
        self.architecture = V2_ARCHITECTURE if winner else ARCHITECTURE
        self.format = V2_FORMAT if winner else FORMAT
        branch = WinnerBranch if winner else Branch
        if stabilized:
            generator_variant = "stabilized"
        if generator_variant != "baseline":
            if not winner or generator_variant not in GENERATOR_FORMATS:
                raise ValueError("Unknown cycle28 generator geometry")
            self.format = GENERATOR_FORMATS[generator_variant]
            self.architecture = GENERATOR_GEOMETRY[self.format]
            branch = partial(WinnerBranch, alpha=self.architecture["alpha"],
                             normalize_router="router_input_norm" in self.architecture,
                             sequence_mean=self.architecture.get("router_sequence_mean",False),
                             position_code="position_code" in self.architecture)
        self.particles = nn.Parameter(torch.randn(self.architecture["particles"], self.architecture["particle_dim"]))
        self.field_blend = None
        self.neutral_field = None
        if "field_blend" in self.architecture:
            caption_width = getattr(transformer.config, "text_embed_dim", None)
            if caption_width is None:
                caption_width = getattr(transformer.config, "cross_attention_dim", None)
            if caption_width != 16:
                raise ValueError("The dual-field experiment requires the four-token toy runtime")
            self.names = []
            self.branches = nn.ModuleList([WinnerBranch(64,64)])
            mode=self.architecture["field_blend"]
            if mode in FIELD_RESIDUALS:
                self.field_blend = SharedCaptionDisplacement(scalar_gain=True)
                self.neutral_field = NeutralFieldResidual(transformer.config.out_channels, mode)
            elif mode in ("shared","shared-donor","shared-scalar"):
                self.field_blend = SharedCaptionDisplacement(donor=mode=="shared-donor", scalar_gain=mode=="shared-scalar")
            else:
                self.field_blend = ToyFieldBlend(spatial=mode=="spatial")
            self.velocity_text = self.caption_residual = None
            return
        self.names = [name for name, mod in transformer.named_modules()
                      if isinstance(mod, nn.Linear) and any(name.endswith(t) for t in ARCHITECTURE["targets"])]
        if not self.names:
            raise ValueError("No Anima attention targets found")
        modules = dict(transformer.named_modules())
        self.branches = nn.ModuleList([branch(modules[n].in_features, modules[n].out_features) for n in self.names])
        if generator_variant in CYCLE28_READOUTS:
            self.neutral_field = NeutralFieldResidual(transformer.config.out_channels, CYCLE28_READOUTS[generator_variant])
        self.caption_residual = None
        if "caption_residual_width" in self.architecture:
            with torch.random.fork_rng(devices=[]):
                self.caption_residual = NeutralCaptionResidual(transformer.config.text_embed_dim,
                                                               self.architecture["caption_residual_width"])
        self.velocity_text = None
        if "velocity_text_attention" in self.architecture:
            with torch.random.fork_rng(devices=[]):
                self.velocity_text = PosTextModulator(transformer.config.out_channels, transformer.config.text_embed_dim,
                    shuffle_positions=self.architecture["velocity_text_attention"] == "shuffled",
                    token_order=self.architecture.get("token_order"))

    @classmethod
    def for_export(cls, transformer, path):
        from safetensors import safe_open
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            meta = json.loads(handle.metadata()["anima"])
        for variant, tag in GENERATOR_FORMATS.items():
            if tag == meta["format"]:
                return cls(transformer, winner=True, generator_variant=variant)
        return cls(transformer)

    def export(self, path, *, model_identity, normalization, manifest_hash, step, ema=None):
        if not model_identity or not normalization or len(manifest_hash) != 64:
            raise ValueError("Native exports require model, normalization and manifest provenance")
        metadata = dict(format=self.format, architecture=self.architecture, targets=self.names,
                        model_identity=model_identity, normalization=normalization,
                        manifest_sha256=manifest_hash, step=step, weights="ema" if ema is not None else "live")
        state = self.state_dict() if ema is None else ema
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError("Exports are immutable; use a new checkpoint path")
        tmp = path.with_suffix(".tmp")
        save_file({k: v.detach().cpu().contiguous() for k, v in state.items()}, str(tmp),
                  metadata={"anima": canonical(metadata)})
        tmp.replace(path)
        return file_hash(path)

    def load_export(self, path, *, model_identity):
        from safetensors import safe_open
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = json.loads(f.metadata()["anima"])
        if meta["format"] != self.format or meta["architecture"] != self.architecture or meta["targets"] != self.names:
            raise ValueError("Incompatible particle architecture")
        from .provenance import checkpoint_identity_accepted
        if not checkpoint_identity_accepted(meta["model_identity"], model_identity):
            raise ValueError("Checkpoint belongs to a different model runtime")
        state = validated_tensor_state(load_file(str(path)), self.state_dict())
        self.load_state_dict(state, strict=True)
        return meta


class Mixer(RoutedMixer):
    def add(self, name, adapter):
        super().add(name, adapter)
        if (getattr(adapter,"architecture",{}).get("edit_before_cast")
                or getattr(adapter,"architecture",{}).get("neutral_readout")):
            self.uses_input_field = True
        if getattr(adapter,"field_blend",None) is not None and getattr(self,"_blend_hook",None) not in self.handles:
            self._blend_hook = self.transformer.register_forward_hook(self._blend_fields,with_kwargs=True)
            self.handles.append(self._blend_hook)
        if getattr(adapter, "caption_residual", None) is not None and getattr(self, "_caption_hook", None) not in self.handles:
            self._caption_hook = self.transformer.register_forward_pre_hook(self._rewrite_caption, with_kwargs=True)
            self.handles.append(self._caption_hook)
        if getattr(adapter, "velocity_text", None) is not None and getattr(self, "_velocity_hook", None) not in self.handles:
            self._velocity_hook = self.transformer.register_forward_hook(self._modulate_velocity, with_kwargs=True)
            self.handles.append(self._velocity_hook)

    def input_field(self, caption, model_dtype, predict):
        """Mix dual fields from the caller's original neutral caption before model precision conversion."""
        active = [(self.adapters[k],self.strengths[k]) for k in sorted(self.adapters) if self.strengths.get(k,0.)]
        readouts = [(a.neutral_field, strength) for a, strength in active if a.architecture.get("neutral_readout")]
        if readouts:
            if any(a.field_blend is not None for a, _ in active):
                raise ValueError("The native-velocity readout requires the projection-based runtime")
            with self.scales({}), torch.no_grad():
                neutral = predict(caption)
            field = predict(caption)
            for head, strength in readouts:
                field = field + strength * head(neutral)
            return field.to(model_dtype).float()
        if not any(getattr(a,"architecture",{}).get("edit_before_cast") for a,_ in active):
            return predict(caption)
        # The shared mixer requires compatible projection targets. Dual field
        # formats all have empty target lists and can be composed additively.
        if any(getattr(a,"field_blend",None) is None for a,_ in active):
            raise ValueError("Incompatible generator attached with a toy dual-field adapter")
        with self.scales({}):
            base = predict(caption).detach()
            mixed=base
            for adapter,strength in active:
                if adapter.format != SCALAR_FORMAT and adapter.neutral_field is None and base.shape[-3:] != (1,4,4):
                    raise ValueError("This spatial comparison requires a 4x4 toy field")
                source=caption.float() if adapter.architecture.get("edit_before_cast") else caption.to(model_dtype)
                edit,mask=adapter.field_blend(source,adapter.branches[0],adapter.particles)
                edited=source.float()+strength*edit
                mixed=mixed+mask*(predict(edited)-base)
                if adapter.neutral_field is not None:
                    mixed = mixed + strength * adapter.neutral_field(base)
            return mixed.to(model_dtype).float()

    def _blend_fields(self, module, args, kwargs, output):
        active = [(self.adapters[k],self.strengths[k]) for k in sorted(self.adapters)
                  if self.strengths.get(k,0.) and getattr(self.adapters[k],"field_blend",None) is not None]
        if not active:
            return output
        if any(a.architecture.get("edit_before_cast") for a,_ in active):
            raise ValueError("Use runtime.predict to supply the original neutral caption before casting")
        original = output[0] if isinstance(output,tuple) else output.sample
        if original.shape[-3:] != (1,4,4):
            raise ValueError("This spatial field blend is calibrated for a single 4x4 toy field")
        caption = kwargs["encoder_hidden_states"] if "encoder_hidden_states" in kwargs else args[2]
        base = original.detach().float()
        mixed = base
        for adapter, strength in active:
            edit, mask = adapter.field_blend(caption,adapter.branches[0],adapter.particles)
            edited = (caption.float() + strength*edit).to(caption.dtype)
            # Calling the frozen module's forward directly skips this outer hook.
            # These adapters have no internal projection hooks.
            if "encoder_hidden_states" in kwargs:
                other = module.forward(*args,**dict(kwargs,encoder_hidden_states=edited))
            else:
                other = module.forward(*args[:2],edited,*args[3:],**kwargs)
            field = other[0] if isinstance(other,tuple) else other.sample
            mixed = mixed + mask*(field.float()-base)
        out = mixed.to(original.dtype)
        return (out,*output[1:]) if isinstance(output,tuple) else type(output)(**(dict(output)|{"sample":out}))

    def _rewrite_caption(self, module, args, kwargs):
        active = [(self.adapters[k].caption_residual, self.strengths[k]) for k in sorted(self.adapters)
                  if self.strengths.get(k, 0.) and getattr(self.adapters[k], "caption_residual", None) is not None]
        if not active:
            return
        context = kwargs["encoder_hidden_states"] if "encoder_hidden_states" in kwargs else args[2]
        text = context[0] if isinstance(context, tuple) else context
        mask = kwargs.get("attention_mask", args[4] if len(args) > 4 else None)
        delta = sum(scale * edit(text, mask) for edit, scale in active)
        rewritten = (text.float() + delta).to(text.dtype)
        if isinstance(context, tuple):
            rewritten = (rewritten, *context[1:])
        if "encoder_hidden_states" in kwargs:
            return args, dict(kwargs, encoder_hidden_states=rewritten)
        return (*args[:2], rewritten, *args[3:]), kwargs

    def _modulate_velocity(self, module, args, kwargs, output):
        active = [(self.adapters[k].velocity_text, self.strengths[k]) for k in sorted(self.adapters)
                  if self.strengths.get(k, 0.) and getattr(self.adapters[k], "velocity_text", None) is not None]
        if not active:
            return output
        caption = kwargs.get("encoder_hidden_states", args[2] if len(args)>2 else None)
        if isinstance(caption, tuple):
            caption = caption[0]
        mask = kwargs.get("attention_mask", args[4] if len(args)>4 else None)
        field = output[0] if isinstance(output, tuple) else output.sample
        delta = sum(scale * mod(field, caption, mask) for mod,scale in active)
        field = field + delta.to(field.dtype)
        return (field, *output[1:]) if isinstance(output, tuple) else type(output)(**(dict(output) | {"sample":field}))

    def set_mix(self, mix, energy):
        strengths = normalized_strengths(mix, energy)
        if any(value and name not in self.adapters for name, value in strengths.items()):
            raise ValueError("Select a checkpoint for every active slider")
        self.strengths = strengths
        return strengths


def init_ema(adapter):
    return {k: v.detach().clone() for k, v in adapter.state_dict().items()}


@torch.no_grad()
def update_ema(ema, adapter):
    decay = float(winning_formulation().spec["ema"])
    for k, v in adapter.state_dict().items():
        ema[k].lerp_(v, 1. - decay)
