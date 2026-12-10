"""Explicit opt-in fresh-components policy for current Anima training.

Use the admitted public ParticleGAN initializer.
Only down matrices receive host-scale QR; declared banks receive R2Normal.
Every other owned parameter is explicitly KEEP.  Original model modules,
Parameter objects, forward methods and optimizer ownership remain untouched.
The product factory must supply truthful construction intent before optimizers;
this helper cannot detect arbitrary earlier load_state_dict calls.
"""
from dataclasses import dataclass
import hashlib
from importlib import metadata
import json
import math
from pathlib import Path

import torch
from torch import nn
from particlegan import init as pg_init
from lumen_studio.core_source import PG_VERSION

INIT_SHA256 = "251dd041951c579a82bcaa5f8c83ba1e465e89abb99a939a153f753c314dddfc"
SCHEMA = "product-owned-ParticleGAN 0.16.0-downQR-bankR2-KEEP-fresh-initialization-v1"
MARKER = "_fresh_ParticleGAN 0.16.0_initialization_receipt_sha256"
POLICIES = {"anima": "anima-fresh-downQR-sqrt5-bankR2std1-otherKEEP-v1"}


@dataclass(frozen=True)
class Construction:
    mode: str
    cohort_id: str
    options_sha256: str
    restored_from: str | None = None
    completed_steps: int = 0


class _DeclaredOwnedParameters(nn.Module):
    """Private declarations only; host classes/global host declarations stay exact."""
    def __init__(self, rows):
        super().__init__()
        self.specs = {}
        for index, row in enumerate(rows):
            name = f"p{index}"
            self.register_parameter(name, row["parameter"])
            self.specs[name] = row["distribution"]


pg_init.register(_DeclaredOwnedParameters, lambda module: module.specs)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def source_record(path):
    p = Path(path).absolute()
    raw = p.read_bytes()
    return dict(file=p.name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def tensor_sha(value):
    # A fresh flat allocation avoids singleton zero-stride Float->Byte views.
    flat = torch.empty(value.numel(), dtype=value.dtype, device="cpu")
    flat.copy_(value.detach().reshape(-1).cpu())
    return hashlib.sha256(flat.view(torch.uint8).numpy().tobytes()).hexdigest()


def parameter_seed(policy, seed, name):
    return int.from_bytes(hashlib.sha256(f"{policy}:{seed}:{name}".encode()).digest()[:8], "big") % 2**63


def _bias_free_linear(leaf):
    if (type(leaf) is not nn.Linear or leaf.bias is not None or any(leaf.children())
            or list(leaf.buffers()) or nn.utils.parametrize.is_parametrized(leaf)
            or set(leaf._parameters) != {"weight", "bias"}
            or type(leaf.weight) is not nn.Parameter or not leaf.weight.requires_grad
            or tuple(leaf.weight.shape) != (leaf.out_features, leaf.in_features)):
        raise ValueError("exact original ordinary bias-free Linear Parameter required")
    return leaf.weight


def policies(product, adapter, critic, *, particles=None, iris_profile=None):
    """Anima only: all actual trainables are declared once; pretrained root excluded."""
    if product != "anima" or iris_profile is not None:
        raise ValueError("this explicit versioned entry is Anima only")
    from lumen_studio.particles import ParticleAdapter
    from lumen_studio.engine_training import NativeFieldCritic
    from lumen_studio.comparison import ComparisonCritic, PairedFormCritic
    from lumen_studio.edit_coordinate_critic import EditCoordinateCritic
    from lumen_studio.joint_critic import NativeJointCritic
    from particle_sliders.joint2 import JointComparatorCritic
    if type(adapter) is not ParticleAdapter or type(critic) not in (
            NativeFieldCritic, ComparisonCritic, PairedFormCritic, EditCoordinateCritic, NativeJointCritic,
            JointComparatorCritic):
        raise ValueError("exact original Anima adapter and critic classes required")
    rows, by_id, storages = [], {}, set()
    for prefix, root in (("adapter", adapter), ("critic", critic)):
        for name, parameter in root.named_parameters(remove_duplicate=False):
            if not parameter.requires_grad:
                raise ValueError("all added component parameters must be owned trainables")
            if id(parameter) in by_id:
                raise ValueError("aliased component parameter ownership")
            row = dict(parameter=parameter, name=prefix + "." + name,
                       distribution=pg_init.KEEP, role="constructor-law-KEEP")
            rows.append(row)
            by_id[id(parameter)] = row
    if (type(particles) is not nn.Parameter or tuple(particles.shape) != (adapter.architecture["particles"], 4)
            or adapter.particles is not particles or id(particles) not in by_id):
        raise ValueError("the existing actual adapter bank Parameter is required")
    by_id[id(particles)].update(distribution=pg_init.R2Normal(0., 1.), role="declared-bank-R2")
    if not list(adapter.branches):
        raise ValueError("empty adapter cannot receive a receipt")
    for branch in adapter.branches:
        down, up = _bias_free_linear(branch.down), _bias_free_linear(branch.up)
        if id(down) not in by_id or id(up) not in by_id or not bool(torch.all(up == 0)):
            raise ValueError("original owned down and protected zero-UP required")
        bound = 1 / math.sqrt(branch.down.in_features)  # original a=sqrt(5) host law
        by_id[id(down)].update(distribution=pg_init.Uniform(-bound, bound), role="declared-host-scale-down-QR")
        by_id[id(up)].update(distribution=pg_init.KEEP, role="protected-zero-UP")
    for row in rows:
        p = row["parameter"]
        if (type(p) is not nn.Parameter or p.grad is not None or not p.is_contiguous()
                or not p.is_floating_point() or p.is_complex() or p.device.type == "meta"
                or not bool(torch.isfinite(p).all()) or hasattr(p, MARKER)):
            raise ValueError("fresh materialized owned real Parameter required")
        storage = (str(p.device), p.untyped_storage().data_ptr())
        if p.numel() and storage in storages:
            raise ValueError("owned parameters share storage")
        if p.numel(): storages.add(storage)
    return rows


def initialize(product, adapter, critic, *, construction, options, seed, source_identity,
               particles=None, iris_profile=None, optimizers=()):
    """One fresh opt-in call before optimizers; restore paths must never call it."""
    if (not isinstance(construction, Construction) or construction.mode != "fresh"
            or type(construction.completed_steps) is not int or construction.completed_steps != 0 or construction.restored_from is not None
            or not construction.cohort_id or construction.options_sha256 != hashlib.sha256(canonical(options).encode()).hexdigest()
            or not isinstance(optimizers, (tuple, list)) or len(optimizers) != 0 or type(seed) is not int or not 0 <= seed < 2**63
            or not isinstance(source_identity, dict) or not source_identity):
        raise ValueError("truthful fresh construction before optimizers required; resume/inference never initialize")
    # The released initializer bytes match the original policy's source.
    if metadata.version("particlegan") != PG_VERSION or source_record(pg_init.__file__)["sha256"] != INIT_SHA256:
        raise ValueError("admitted ParticleGAN release and initializer source required")
    rows = policies(product, adapter, critic, particles=particles, iris_profile=iris_profile)
    policy = POLICIES[product]
    before = [tensor_sha(row["parameter"]) for row in rows]
    ids = [id(row["parameter"]) for row in rows]
    holder = _DeclaredOwnedParameters(rows)
    seeds = {f"p{i}": parameter_seed(policy, seed, row["name"]) for i, row in enumerate(rows)}
    # Strict complete private declarations; no patch to host/global layer declarations.
    pg_init.deterministic_orthogonal_(holder, strict=True, parameter_seeds=seeds)
    if ids != [id(row["parameter"]) for row in rows]:
        raise RuntimeError("initializer replaced an owned Parameter")
    detail = []
    for i, row in enumerate(rows):
        after = tensor_sha(row["parameter"])
        if row["distribution"] is pg_init.KEEP and before[i] != after:
            raise RuntimeError("explicit constructor/zero-UP KEEP changed")
        detail.append(dict(name=row["name"], role=row["role"], shape=list(row["parameter"].shape),
            dtype=str(row["parameter"].dtype), seed=seeds[f"p{i}"],
            distribution=repr(row["distribution"]), before_sha256=before[i], after_sha256=after))
    receipt = dict(schema=SCHEMA, policy=policy, product=product, cohort_id=construction.cohort_id,
        completed_steps=0, restored_from=None, seed=seed, source_identity=source_identity,
        initializer=source_record(pg_init.__file__), helper=source_record(__file__),
        parameter_identity_preserved=True, parameter_policies=detail, selection="raw", ema_decay=None)
    digest = hashlib.sha256(canonical(receipt).encode()).hexdigest()
    for row in rows: setattr(row["parameter"], MARKER, digest)
    return receipt
