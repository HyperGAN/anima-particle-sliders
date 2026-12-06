"""Architectures executed by the Anima-form toy in its 0.16.2 campaign."""
from dataclasses import dataclass
import hashlib
from math import prod, pi

import torch
from torch import nn
from particle_sliders.reference import RoutedMLP, _SetBlock


@dataclass(frozen=True)
class Architecture:
    rank: int
    particles: int
    branch_width: int
    critic_tokens: int
    critic_width: int
    per_position: bool


BASE = "gmix-base"
V2 = "anima-v2"
ARCHITECTURES = {
    BASE: Architecture(8, 128, 48, 8, 48, False),
    # cycle28 recorded d_tokens=16 but PerPositionCritic constructed 4 x 32.
    V2: Architecture(16, 256, 96, 4, 32, True),
}


class SequenceRouter(nn.Module):
    """Route by the local projected token and the mean over its own sequence."""
    def __init__(self, router, *, position_code=False):
        super().__init__()
        old = router[0]
        self.position_code = position_code
        new = nn.Linear(2*old.in_features + (4 if position_code else 0), old.out_features)
        with torch.no_grad():
            new.weight[:, :old.in_features].copy_(old.weight)
            new.weight[:, old.in_features:].zero_()
            new.bias.copy_(old.bias)
        router[0] = new
        self.network = router

    def forward(self, tokens):
        # Projection inputs are [batch, tokens, channels] or one [tokens, channels] sequence.
        mean = tokens.mean(dim=-2, keepdim=True).expand_as(tokens)
        features = [tokens, mean]
        if self.position_code:
            length = tokens.shape[-2]
            index = torch.linspace(-1, 1, length, device=tokens.device, dtype=tokens.dtype)
            position = torch.stack((index, index.sin(), index.cos(), (2 * index).cos()), dim=-1)
            features.append(position.expand(*tokens.shape[:-2], length, 4))
        return self.network(torch.cat(features, dim=-1))


class WinnerBranch(nn.Module):
    def __init__(self, inputs, outputs, *, stabilized=False, alpha=8, normalize_router=False, sequence_mean=False, position_code=False):
        super().__init__()
        arch = ARCHITECTURES[V2]
        self.down = nn.Linear(inputs, arch.rank, bias=False)
        self.routed = RoutedMLP(arch.rank, arch.rank, z_dim=4, width=arch.branch_width, router_width=16)
        self.alpha = 16 if stabilized else alpha
        if stabilized or normalize_router:
            self.routed.router = nn.Sequential(nn.LayerNorm(arch.rank, elementwise_affine=False), self.routed.router)
        if sequence_mean:
            with torch.random.fork_rng(devices=[]):
                self.routed.router = SequenceRouter(self.routed.router, position_code=position_code)
        self.up = nn.Linear(arch.rank, outputs, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=5 ** .5)
        nn.init.zeros_(self.up.weight)

    def forward(self, x, particles):
        return self.up(self.routed(self.down(x.float()), particles)) * (self.alpha / self.down.out_features)


class ToyFieldBlend(nn.Module):
    """Learn a caption perturbation and independent spatial mixing of two frozen field evaluations."""
    def __init__(self, *, spatial):
        super().__init__()
        self.spatial = spatial
        self.edit = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 64))
        self.mask = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 16))
        nn.init.normal_(self.edit[-1].weight, std=.02)
        nn.init.zeros_(self.edit[-1].bias)
        nn.init.zeros_(self.mask[-1].weight)
        nn.init.zeros_(self.mask[-1].bias)
        self.amplitude = nn.Parameter(torch.tensor([.54]))

    def forward(self, caption, branch, particles):
        if caption.shape[1:] != (4, 16):
            raise ValueError("This toy editor expects four neutral tokens of width 16")
        flat = caption.float().flatten(1)
        # The same routed bank acts on the caption in both arms. Neither arm
        # modifies internal Q/K/V/O. Its zero-up residual starts exactly at zero.
        edit = self.edit(flat) + branch(flat, particles)
        logits = self.mask(flat).reshape(-1, 1, 1, 4, 4)
        if not self.spatial:
            logits = logits.mean((-2, -1), keepdim=True)
        mask = torch.nn.functional.softplus(self.amplitude) * logits.sigmoid()
        return edit.reshape_as(caption), mask


class TokenBasisFieldBlend(ToyFieldBlend):
    """Turn ordered neutral tokens into coefficients of a generic two-dimensional spatial basis."""
    def __init__(self, *, fixed_mean):
        super().__init__(spatial=True)
        del self.mask, self.amplitude
        self.fixed_mean=fixed_mean
        self.register_buffer("mean_caption",torch.zeros(1,4,16))
        self.token=nn.Sequential(nn.LayerNorm(16,elementwise_affine=False),nn.Linear(16,8),nn.GELU())
        self.coefficients=nn.Linear(32,4)
        nn.init.normal_(self.coefficients.weight,std=.02)
        nn.init.zeros_(self.coefficients.bias)

    def mask_for(self,caption,height,width):
        text=self.mean_caption.expand_as(caption) if self.fixed_mean else caption.float()
        c=self.coefficients(self.token(text).flatten(1))
        y,x=torch.meshgrid(torch.linspace(-1,1,height,device=text.device),
                           torch.linspace(-1,1,width,device=text.device),indexing="ij")
        grid=torch.stack((torch.ones_like(x),y,x,y*x))
        logits=torch.einsum("bc,chw->bhw",c,grid)
        return 2*logits.sigmoid()[:,None,None,:,:]

    def forward(self,caption,branch,particles):
        flat=caption.float().flatten(1)
        edit=self.edit(flat)+branch(flat,particles)
        return edit.reshape_as(caption),self.mask_for(caption,4,4)


class NeutralCaptionResidual(nn.Module):
    """Edit the neutral text before frozen attention using token content, order and context."""

    def __init__(self, text_width, width=32):
        super().__init__()
        self.hidden = nn.Linear(2 * text_width + 4, width)
        self.out = nn.Linear(width, text_width)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, caption, attention_mask=None):
        text = caption.float()
        if text.ndim != 3:
            raise ValueError("Expected a batch of neutral caption sequences")
        if attention_mask is None:
            valid = torch.ones_like(text[:, :, :1])
        else:
            if attention_mask.shape != text.shape[:2]:
                raise ValueError("Expected a 2-D caption token mask")
            valid = attention_mask.bool().unsqueeze(-1).to(text.dtype)
        pooled = (text * valid).sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)
        index = torch.linspace(-1, 1, text.shape[1], device=text.device)
        positions = torch.stack((index, (pi*index).sin(), (pi*index).cos(), (2*pi*index).cos()), -1)
        features = torch.cat((text, pooled.expand_as(text), positions.expand(text.shape[0], -1, -1)), -1)
        return valid * self.out(torch.nn.functional.silu(self.hidden(features)))


class PosTextModulator(nn.Module):
    """Single-pass velocity residual from neutral caption tokens and generic 2-D coordinates."""
    def __init__(self, channels, text_width, *, shuffle_positions=False, token_order=None):
        super().__init__()
        if token_order not in (None,"aligned","constant"):
            raise ValueError("Unknown caption token position law")
        self.token_order = token_order
        self.shuffle_positions = shuffle_positions
        self.query = nn.Linear(channels + 6, 32)
        text_inputs = text_width + (4 if token_order is not None else 0)
        self.key = nn.Linear(text_inputs, 32)
        self.value = nn.Linear(text_inputs, 32)
        self.gate = nn.Linear(channels + 6, 32) if token_order is not None else None
        self.out = nn.Linear(32, channels)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, velocity, caption, attention_mask=None):
        b, channels, frames, height, width = velocity.shape
        sites = velocity.movedim(1, -1).reshape(b, -1, channels).float()
        if caption.ndim != 3 or caption.shape[0] != b:
            raise ValueError('Expected a neutral caption sequence per image')
        y, x = torch.meshgrid(torch.linspace(-1, 1, height, device=sites.device),
                              torch.linspace(-1, 1, width, device=sites.device), indexing='ij')
        grid = torch.stack([y, x, (pi*y).sin(), (pi*y).cos(), (pi*x).sin(), (pi*x).cos()], -1)
        coords = grid.reshape(1, height*width, 6).expand(b, -1, -1)
        if self.shuffle_positions:
            # A deterministic null per caption preserves batch independence and the training RNG.
            indices = []
            for row in caption.detach().float().cpu().contiguous().numpy():
                key = int.from_bytes(hashlib.sha256(row.tobytes()).digest()[:8], 'little')
                indices.append(torch.randperm(height*width, generator=torch.Generator().manual_seed(key)))
            order = torch.stack(indices).to(sites.device)
            coords = coords.gather(1, order[:, :, None].expand(-1, -1, 6))
        spatial = torch.cat((sites, coords.repeat(1, frames, 1)), -1)
        query = self.query(spatial)
        text = caption.float()
        if self.token_order is not None:
            u = torch.linspace(-1, 1, caption.shape[1], device=text.device, dtype=text.dtype)
            basis = torch.stack((u, (pi*u).sin(), (pi*u).cos(), (2*pi*u).cos()), -1)
            if self.token_order == "constant":
                basis = basis.mean(0,keepdim=True).expand_as(basis)
            text = torch.cat((text, basis.expand(b,-1,-1)), -1)
        logits = (query @ self.key(text).transpose(-2, -1)) / (query.shape[-1] ** .5)
        if attention_mask is not None:
            if attention_mask.shape != caption.shape[:2]:
                raise ValueError('Expected a 2-D caption token mask')
            logits = logits.masked_fill(~attention_mask.bool()[:,None,:], float('-inf'))
        context = logits.softmax(-1).nan_to_num() @ self.value(text)
        mixed = torch.nn.functional.silu(context) if self.gate is None else torch.nn.functional.silu(self.gate(spatial)) * context
        return self.out(mixed).reshape(b, frames, height, width, channels).movedim(-1,1)


class ComparisonCritic(nn.Module):
    """One shared gmix block. Native spatial sites take the place of toy sequence positions."""
    score_bound = 0

    def __init__(self, architecture, response_shape):
        super().__init__()
        self.arch = arch = ARCHITECTURES[architecture]
        _, channels, _, _, _ = response_shape
        inputs = channels if arch.per_position else prod(response_shape[1:])
        self.mix = nn.Linear(inputs, arch.critic_tokens * arch.critic_width)
        shape = (1, arch.critic_tokens, arch.critic_width)
        self.pos = nn.Parameter(torch.empty((1, *shape) if arch.per_position else shape))
        nn.init.normal_(self.pos, std=.02)
        self.block = _SetBlock(arch.critic_width, 4)
        self.norm = nn.RMSNorm(arch.critic_width, eps=1e-3)
        self.head = nn.Linear(2 * arch.critic_width, 1)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        if not arch.per_position:
            nn.init.normal_(self.mix.bias, std=.02)

    def forward(self, response, condition):
        # Both toy critics ignore the condition and return one raw logit per example.
        sites = response.movedim(1, -1).reshape(response.shape[0], -1, response.shape[1])
        features = sites.flatten(0, 1) if self.arch.per_position else sites.flatten(1)
        tokens = self.mix(features).reshape(-1, self.arch.critic_tokens, self.arch.critic_width)
        tokens = self.block(tokens + self.pos.view(1, self.arch.critic_tokens, self.arch.critic_width), key_padding_mask=None)
        pooled = torch.cat((self.norm(tokens.mean(1)), self.norm(tokens.amax(1))), dim=-1)
        return self.head(pooled).reshape(response.shape[0], -1).mean(1)


class PairedFormCritic(nn.Module):
    """Shared per-site encoder for the two pairs under the engine's common noise."""
    score_bound = 0
    width = 128

    def __init__(self, channels, response_scale, *, spectral_norm, width=128, coordinates="absolute", spatial=False, shuffle_neutral=False, time_mode=None, reference_head=None):
        if coordinates not in ("absolute", "edit") or not 1 <= width <= 512:
            raise ValueError("Invalid paired encoder configuration")
        super().__init__()
        self.width, self.coordinates = width, coordinates
        self.spatial, self.shuffle_neutral = spatial, shuffle_neutral
        self.time_mode = time_mode
        self.response_scale = response_scale
        def linear(inputs, outputs):
            layer = nn.Linear(inputs, outputs)
            return nn.utils.spectral_norm(layer) if spectral_norm else layer
        self.enc = nn.Sequential(linear(2 * channels + (2 if time_mode else 0), self.width), nn.GELU(),
                                 linear(self.width * (2 if spatial else 1), self.width), nn.GELU(), linear(self.width, 1))

        self.reference_head = reference_head
        if reference_head is not None:
            if reference_head not in ("aligned","shuffled") or not spectral_norm or spatial or time_mode is not None or coordinates!="absolute":
                raise ValueError("The paired bilinear head requires the absolute spectrally normalized site encoder")
            projection = nn.Linear(width,width,bias=False)
            nn.init.orthogonal_(projection.weight)
            self.reference_projection = nn.utils.spectral_norm(projection)
            # Keep the initial spectral magnitude at .1 even after SN rescales
            # the orthogonal matrix. The learned magnitude stays below one.
            self.reference_gain = nn.Parameter(torch.tensor([-2.1972246]))
            sequence = torch.randperm(16,generator=torch.Generator().manual_seed(617))
            derangement = torch.empty_like(sequence)
            derangement[sequence] = sequence.roll(1)
            self.register_buffer("reference_order",derangement)

    def paired_bilinear(self,candidate,reference,neutral):
        b = len(reference)
        both = torch.cat((torch.cat((candidate,neutral),1),torch.cat((reference,neutral),1)),0)
        encoded = self.enc[:4](both.movedim(1,-1).reshape(2*b,-1,2*candidate.shape[1]))
        base_candidate,base_reference = self.enc[4](encoded).chunk(2,dim=0)
        features = torch.nn.functional.layer_norm(encoded,(self.width,))
        hc,hr = features.chunk(2,dim=0)
        query = hr
        if self.reference_head == "shuffled":
            if hr.shape[1] != len(self.reference_order):
                raise ValueError("The toy shuffle control expects sixteen field sites")
            query = hr[:,self.reference_order]
        # The learned pair features supply the two sides of the comparison.
        # Center against the same reference so an exact candidate scores zero.
        key = self.reference_projection(query)
        interaction = ((hc-hr)*key).sum(-1) * (self.reference_gain.sigmoid()/self.width**.5)
        return (base_candidate.squeeze(-1)-base_reference.squeeze(-1)+interaction).mean(1)

    def psi(self, candidate, neutral, time_code=None):
        if self.coordinates == "edit":
            candidate = candidate - neutral
        pair = torch.cat((candidate, neutral), dim=1).movedim(1, -1)
        if time_code is not None:
            time_code = time_code[:,None,None,:].expand(-1,pair.shape[1],pair.shape[2],-1)
            pair = torch.cat((pair,time_code),dim=-1)
        if self.spatial:
            hidden = self.enc[1](self.enc[0](pair))
            tiles = torch.nn.functional.avg_pool2d(hidden.movedim(-1, 1), 2, stride=2, ceil_mode=True)
            pooled = tiles.repeat_interleave(2, -2).repeat_interleave(2, -1)
            pooled = pooled[:, :, :hidden.shape[1], :hidden.shape[2]].movedim(1, -1)
            # A nonlinear readout lets neighborhood and site features interact before averaging.
            merged = torch.cat((hidden, pooled), dim=-1)
            return self.enc[4](self.enc[3](self.enc[2](merged))).flatten(1).mean(1)
        return self.enc(pair).flatten(1).mean(1)

    def forward(self, response, condition):
        time_code = None
        if self.time_mode is not None:
            time = condition[:, -1]
            condition = condition[:, :-1]
            if self.time_mode == "shuffled":
                time = time.roll(1,dims=0)
            time_code = torch.stack(((pi*time).sin(),(pi*time).cos()),dim=-1)
        reference, neutral = (part.reshape_as(response) for part in condition.chunk(2, dim=1))
        if self.shuffle_neutral:
            neutral = neutral.roll(1, dims=0)
        candidate = reference + self.response_scale * response
        if self.reference_head is not None:
            return self.paired_bilinear(candidate,reference,neutral)
        return self.psi(candidate, neutral,time_code) - self.psi(reference, neutral,time_code)
