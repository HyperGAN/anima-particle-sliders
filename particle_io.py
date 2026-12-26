"""Strict native checkpoint loading and Diffusers-to-ComfyUI target mapping."""
import json
from pathlib import Path
import re
import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import load_file
from particle_sliders.joint2 import SharedNetBranch, shared_net

try:
    from .lumen_studio.checkpoint_validation import validated_tensor_state
    from .lumen_studio.model_profiles import REGULAR_MODEL, TURBO_MODEL
    from .lumen_studio.particles import (ARCHITECTURE, FORMAT, JOINT2_ARCHITECTURE, JOINT2_FORMAT,
                                         V2_ARCHITECTURE, V2_FORMAT, Branch, WinnerBranch)
    from .lumen_studio.alpha_adapter import ALPHA_FORMAT, alpha_values
    from .single_particle import ORIGINAL_FORMAT as SINGLE_FORMAT, ALPHA_FORMAT as SINGLE_ALPHA_FORMAT, SINGLE_ARCH, alpha_values as single_alphas
except ImportError:
    from lumen_studio.checkpoint_validation import validated_tensor_state
    from lumen_studio.model_profiles import REGULAR_MODEL, TURBO_MODEL
    from lumen_studio.particles import (ARCHITECTURE, FORMAT, JOINT2_ARCHITECTURE, JOINT2_FORMAT,
                                        V2_ARCHITECTURE, V2_FORMAT, Branch, WinnerBranch)
    from lumen_studio.alpha_adapter import ALPHA_FORMAT, alpha_values
    from single_particle import ORIGINAL_FORMAT as SINGLE_FORMAT, ALPHA_FORMAT as SINGLE_ALPHA_FORMAT, SINGLE_ARCH, alpha_values as single_alphas


def native_architecture(format_name):
    if format_name in (SINGLE_FORMAT, SINGLE_ALPHA_FORMAT):
        return SINGLE_ARCH
    if format_name == V2_FORMAT:
        return V2_ARCHITECTURE
    if format_name == JOINT2_FORMAT:
        return JOINT2_ARCHITECTURE
    return ARCHITECTURE


def comfy_name(name):
    match = re.fullmatch(r'transformer_blocks\.(\d+)\.(attn[12])\.(to_q|to_k|to_v|to_out\.0)', name)
    if not match:
        raise ValueError(f'Unsupported projection: {name}')
    block, attention, projection = match.groups()
    attention = {'attn1':'self_attn','attn2':'cross_attn'}[attention]
    projection = {'to_q':'q_proj','to_k':'k_proj','to_v':'v_proj','to_out.0':'output_proj'}[projection]
    return f'blocks.{block}.{attention}.{projection}'


class ParticleNetwork(nn.Module):
    def __init__(self, state, metadata):
        super().__init__()
        self.names = metadata['targets']
        single=metadata['format'] in (SINGLE_FORMAT,SINGLE_ALPHA_FORMAT)
        joint2 = metadata['format'] == JOINT2_FORMAT
        arch = native_architecture(metadata['format'])
        branch_class = WinnerBranch if metadata['format'] == V2_FORMAT else Branch
        self.particles = nn.Parameter(torch.empty(1 if single else arch['particles'], 4), requires_grad=False)
        if joint2:
            self.net = shared_net()
        self.branches = nn.ModuleList()
        for i,name in enumerate(self.names):
            down=state[f'branches.{i}.down.weight']; up=state[f'branches.{i}.up.weight']
            if down.ndim!=2 or up.ndim!=2 or down.shape[0]!=arch['rank'] or up.shape[1]!=arch['rank']:
                raise ValueError('Invalid particle branch rank')
            branch = (SharedNetBranch(down.shape[1], up.shape[0], self.net) if joint2
                      else branch_class(down.shape[1], up.shape[0]))
            self.branches.append(branch)
        alphas = (single_alphas(metadata,state) if single else alpha_values(metadata, state) if metadata['format'] == ALPHA_FORMAT
                  else [8.] * len(self.names))
        if joint2:
            self.load_state_dict(validated_tensor_state(state, self.state_dict()), strict=True)
        else:
            self.load_state_dict({k:v for k,v in state.items() if not k.endswith('.alpha')},strict=True)
        for branch, alpha in zip(self.branches, alphas):
            if alpha != 8.:
                branch.register_forward_hook(lambda module,args,output,scale=alpha/8.:output*scale)
        self.requires_grad_(False).eval()

    @classmethod
    def load(cls,path, *, block_count=None):
        with safe_open(str(path),framework='pt',device='cpu') as f:
            header = f.metadata() or {}
        if "particle_slider_union" in header:
            if __package__:
                from .lumen_studio.exact_merge import load_exact
            else:
                from lumen_studio.exact_merge import load_exact

            def member(source):
                network, record = cls.load(source, block_count=block_count)
                return network, record["model_identity"]

            return load_exact(path, member)
        metadata = json.loads(header["anima"])
        try:
            from .lumen_studio import particle_merge
        except ImportError:
            from lumen_studio import particle_merge
        merged = metadata['format'] in (particle_merge.FORMAT, particle_merge.V2_UNION_FORMAT)
        expected_arch = (V2_ARCHITECTURE if metadata["format"] == particle_merge.V2_UNION_FORMAT
                         else native_architecture(metadata['format']))
        if (not merged and metadata['format'] not in
                (FORMAT,V2_FORMAT,JOINT2_FORMAT,ALPHA_FORMAT,SINGLE_FORMAT,SINGLE_ALPHA_FORMAT)
                or metadata['architecture'] != expected_arch):
            raise ValueError('Expected a native Anima particle adapter')
        if metadata['format'] == JOINT2_FORMAT and metadata.get('weights') != 'live':
            raise ValueError('Joint2 Anima adapters require live RAW weights')
        model = metadata['model_identity']['model']
        names = metadata['targets']
        if model not in (TURBO_MODEL, REGULAR_MODEL):
            raise ValueError('Unrecognized Anima adapter base')
        depth = 28 if model == TURBO_MODEL else len(names) // 8
        if not depth or (block_count is not None and block_count != depth):
            raise ValueError("Loaded Anima block count differs from the adapter")
        expected = [f'transformer_blocks.{i}.{a}.{p}' for i in range(depth)
                    for a in ('attn1', 'attn2') for p in ('to_q', 'to_k', 'to_v', 'to_out.0')]
        if names != expected:
            raise ValueError('Expected every Anima attention projection in native order')
        state=load_file(str(path))
        if any(not torch.isfinite(v).all() for v in state.values()):
            raise ValueError('Non-finite particle checkpoint')
        with torch.random.fork_rng(devices=[]):
            return (particle_merge.from_state(state, metadata) if merged else cls(state,metadata)), metadata
