"""Read-only diagnostics for the first stock optimizer steps in physical edit coordinates."""
import hashlib
import json

import torch
from torch.nn.functional import cosine_similarity


def tensor_hash(tensors):
    h = hashlib.sha256()
    for name, tensor in sorted(tensors.items()):
        if tensor is None:
            continue
        t = tensor.detach().cpu().contiguous()
        h.update(str((name, t.shape, t.dtype)).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def cosine(a, b):
    return cosine_similarity(a.double().reshape(1,-1), b.double().reshape(1,-1)).item()


class CaptionProbe:
    def __init__(self, owner, rt, data, scale, seed, kind, basis):
        from located_screen import digest
        if basis is None:
            raise ValueError("A neutral calibration file is required")
        raw = json.loads(basis.read_text())
        if raw["seed"] != seed or not raw["finite_gate"]:
            raise ValueError("Neutral calibration failed the physical gate or used a different backbone")
        self.basis_sha = digest(basis)
        self.owner, self.card, self.data, self.scale = owner, rt, data, scale
        self.gate = owner.adapter.field_blend
        self.opt = type(owner.game.opt_g).__name__
        self.rows = []
        with torch.no_grad():
            original = self.edit()
            metric = raw["metrics"][kind]
            # Match finite response RMS at the measured radius; this includes the common tangent rescaling.
            self.factor = metric["linear_gain"] * metric["finite_scalar"] / 3.7
            P = torch.tensor(raw["bases"][kind], device=rt.device, dtype=self.gate.caption_map.dtype)
            self.gate.caption_map.copy_(self.factor * P)
            if not torch.equal(original, self.edit()):
                raise ValueError("Changing the basis altered the physical initial edit")
            d, m = self.gate(data.tokens, owner.adapter.branches[0], owner.adapter.particles)
            self.initial = self.edit()
            self.previous = self.initial.clone()
            self.start = dict(
                edit=tensor_hash({"edit":d,"mask":m}),
                parameters=tensor_hash(dict(owner.adapter.named_parameters())),
                critic=tensor_hash(owner.game.critic.state_dict()),
                rng=tensor_hash({**{k:v.get_state() for k,v in owner.game.streams.items()},
                        "model_cpu":owner.game.model_cpu_rng, "model_cuda":owner.game.model_cuda_rng}))
        # Evaluation only. This reference derivative never touches the optimizer or its parameter gradients.
        self.initial_reference = self.reference_direction()

    @torch.no_grad()
    def edit(self):
        return self.gate.shared_edit(self.owner.adapter.branches[0], self.owner.adapter.particles).detach().clone()

    def reference_direction(self):
        rt, d = self.card, self.data
        c, x = d.tokens[:16], d.x[:16]
        with torch.no_grad(), rt.mixer.scales({}):
            base = rt.predict(x, 650., c)
            target = d.predictor(rt, 1., self.scale, slice(0,16))(x, 650., None)
            edit, mask = self.gate(c, self.owner.adapter.branches[0], self.owner.adapter.particles)
            physical = self.edit()
            gain = (edit * physical).sum((1,2)) / physical.square().sum().clamp_min(1e-20)
        with torch.enable_grad(), rt.mixer.scales({}):
            candidate = physical.requires_grad_(True)
            edited = rt.predict(x,650.,c+gain[:,None,None]*candidate)
            error = (base.float()+mask*(edited.float()-base.float())-target.float()).square().mean()
            return -torch.autograd.grad(error,candidate)[0].detach()

    def observe(self, tick):
        current = self.edit()
        if tick <= 50:
            self.rows.append(cosine(current-self.previous, self.initial_reference))
        self.previous = current

    def report(self):
        final = self.edit()
        # The construction of the planted shift is available only to this read-only evaluation.
        truth = self.data.shift.mean(0)
        return dict(optimizer=self.opt, basis_sha=self.basis_sha, factor=self.factor, initial=self.start,
            initial_caption_cosine=cosine(self.initial,truth),final_caption_cosine=cosine(final,truth),
            cumulative_update_reference_cosine=cosine(final-self.initial,self.initial_reference),
            reference_truth_cosine=cosine(self.initial_reference,truth), first_50_step_reference_cosines=self.rows)
