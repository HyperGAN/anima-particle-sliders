"""Fresh Anima training uses the joint2 winner; archived formats keep loading.

These checks need no diffusers: a small fake transformer carries the four
Anima attention targets the product binds.
"""
from dataclasses import dataclass
import json

import pytest
import torch
from torch import nn

from particle_sliders.joint2 import (
    PROFILE, JointComparatorCritic, SharedMixingNet, SharedNetBranch, geometry, pair_condition,
)
from lumen_studio.comparison import WinnerBranch
from lumen_studio.joint_critic import JOINT2, NativeJointCritic, joint2_geometry, native_joint2_critic
from lumen_studio.paired_profile import DEFAULT_FORMULATION, JOINT_1600_FORMULATION, study_formulation
from lumen_studio.particles import JOINT2_FORMAT, V2_FORMAT, Mixer, ParticleAdapter


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.to_q, self.to_k, self.to_v = (nn.Linear(width, width) for _ in range(3))
        self.to_out = nn.ModuleList([nn.Linear(width, width)])

    def forward(self, x):
        return self.to_out[0](self.to_q(x) + self.to_k(x) + self.to_v(x))


class FakeTransformer(nn.Module):
    def __init__(self, width=8, blocks=2):
        super().__init__()
        self.blocks = nn.ModuleList([Attention(width) for _ in range(blocks)])
        self.requires_grad_(False)

    def forward(self, x):
        for block in self.blocks:
            x = x + block(x)
        return x


@dataclass(frozen=True)
class Row:
    row: dict
    target: torch.Tensor
    neutral: torch.Tensor


IDENTITY = dict(model="fake-anima", sha256="0" * 64, identity_schema="portable-model-v1",
                environment_sha256="1" * 64, runtime_sha256="2" * 64)


def export(adapter, path):
    return adapter.export(path, model_identity=IDENTITY, normalization=dict(cache_fingerprint="f"),
                          manifest_hash="a" * 64, step=3)


def test_default_study_formulation_is_joint2_and_softmin_studies_keep_their_stamp(tmp_path, monkeypatch):
    monkeypatch.delenv("ANIMA_TRAINING_FORMULATION", raising=False)
    assert DEFAULT_FORMULATION == PROFILE == "particle-joint2-r16-v1"
    assert study_formulation(tmp_path / "fresh") == PROFILE
    archived = tmp_path / "archived"
    archived.mkdir()
    (archived / "training-formulation.json").write_text(
        json.dumps({"schema": 1, "formulation": JOINT_1600_FORMULATION}))
    assert study_formulation(archived) == JOINT_1600_FORMULATION


def test_fresh_adapter_is_shared_net_rank16_with_one_net_and_bank(tmp_path):
    torch.manual_seed(0)
    host = FakeTransformer()
    adapter = ParticleAdapter(host, joint2=True)
    branches = list(adapter.branches)
    assert len(branches) == len(adapter.names) == 8
    assert all(type(b) is SharedNetBranch and b.net is adapter.net for b in branches)
    assert isinstance(adapter.net, SharedMixingNet)
    assert tuple(adapter.particles.shape) == (256, 4)
    assert all(b.down.out_features == 16 and b.scale == 0.5 and not torch.count_nonzero(b.up.weight) for b in branches)
    # The shared net is saved once, by the adapter that owns it.
    keys = adapter.state_dict().keys()
    assert sum(key.startswith("net.") for key in keys) == len(list(adapter.net.state_dict()))
    assert not any(key.startswith("branches.") and ".net." in key for key in keys)
    assert adapter.architecture["formulation"] == PROFILE and adapter.format == JOINT2_FORMAT

    # Zero output at init through the product mixer, then a RAW round trip.
    mixer = Mixer(host)
    mixer.add("fresh", adapter)
    x = torch.randn(3, 8)
    base = host(x)
    with mixer.scales({"fresh": 1.}):
        assert torch.equal(host(x), base)
    with torch.no_grad():
        for branch in branches:
            branch.up.weight.normal_()
    with mixer.scales({"fresh": 1.}):
        trained = host(x)
    assert not torch.equal(trained, base)
    mixer.close()
    path = tmp_path / "joint2.safetensors"
    export(adapter, path)
    loaded = ParticleAdapter.for_export(host, path)
    meta = loaded.load_export(path, model_identity=IDENTITY)
    assert meta["format"] == JOINT2_FORMAT and meta["architecture"]["generator"] == "shared-net"
    assert all(b.net is loaded.net for b in loaded.branches)
    replay = Mixer(host)
    replay.add("loaded", loaded)
    with replay.scales({"loaded": 1.}):
        torch.testing.assert_close(host(x), trained, rtol=0, atol=0)
    replay.close()


def test_archived_dperpos_raw_still_loads_its_own_branches(tmp_path):
    torch.manual_seed(1)
    host = FakeTransformer()
    archived = ParticleAdapter(host, winner=True)
    path = tmp_path / "dperpos.safetensors"
    export(archived, path)
    loaded = ParticleAdapter.for_export(host, path)
    assert loaded.format == V2_FORMAT and all(type(b) is WinnerBranch for b in loaded.branches)
    loaded.load_export(path, model_identity=IDENTITY)
    for key, value in archived.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value)
    with pytest.raises(ValueError, match="Incompatible"):
        ParticleAdapter(host, joint2=True).load_export(path, model_identity=IDENTITY)


def test_joint2_raw_replays_across_the_paired_profile_and_hypergan_upgrades(tmp_path):
    from types import SimpleNamespace
    from lumen_studio.contracts import file_hash
    from lumen_studio.particle_merge import load_for_runtime
    from lumen_studio.provenance import ROOT, cache_runtime_compatibility

    model = "circlestone-labs/Anima:turbo-v1.1"
    replay = json.loads((ROOT / "configs/anima/hypergan-replay.json").read_text())
    profile = replay["models"][model]
    old = dict(IDENTITY, model=model, runtime_sha256=profile["recorded_runtime"],
               environment_sha256="73c26ba9f76a9d5e2bd04b5fd2294bae29ecf0e1df1bb3f6e45c04013a1e3892")
    current = dict(old, runtime_sha256=profile["current_runtime"],
                   environment_sha256=file_hash(ROOT / "configs/anima/requirements.lock"))
    assert current != old
    host = FakeTransformer()
    adapter = ParticleAdapter(host, joint2=True)
    with torch.no_grad():
        for branch in adapter.branches:
            branch.up.weight.normal_(0, 0.03)
    sources = [old] + [dict(current, environment_sha256=stamp) for stamp in replay["prior_environments"]]
    for source in sources:
        path = tmp_path / f"joint2-{source['environment_sha256']}.safetensors"
        adapter.export(path, model_identity=source, normalization={"cache_fingerprint": "f"},
                       manifest_hash="a" * 64, step=3)
        runtime = SimpleNamespace(transformer=host, device="cpu", identity=current)
        restored = load_for_runtime(runtime, path)
        for key, value in adapter.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[key], value, atol=0, rtol=0)
        runtime.identity = dict(current, runtime_sha256="changed")
        with pytest.raises(ValueError, match="different model runtime"):
            load_for_runtime(runtime, path)
        with pytest.raises(ValueError, match="Cached teacher runtime differs"):
            cache_runtime_compatibility(tmp_path, source, current, "f")


def test_native_joint2_critic_is_the_core_comparator_on_nchw_fields():
    torch.manual_seed(2)
    critic = native_joint2_critic(4)
    assert type(critic) is JointComparatorCritic and critic.form == "joint2" and critic.channel_axis == 1
    target, neutral = torch.randn(2, 4, 3, 5), torch.randn(2, 4, 3, 5)
    condition = pair_condition(target, neutral)
    assert torch.equal(critic(torch.zeros_like(target), condition), torch.zeros(2))
    response = torch.randn_like(target)
    candidate = target + response
    forward = critic(response, condition)
    swapped = 0.5 * (critic.j(target, candidate, neutral) - critic.j(candidate, target, neutral))
    assert torch.equal(forward + swapped, torch.zeros(2))
    assert joint2_geometry() == geometry("joint2") and joint2_geometry()["pooling"] == "mean"
    assert JOINT2 == "joint2"


def test_archived_softmin_critic_rebuilds_from_the_retired_stamp():
    from particle_sliders.reference import JointSoftMinPairErrorCritic
    critic = NativeJointCritic(channels=4, response_scale=1.)
    assert type(critic.joint) is JointSoftMinPairErrorCritic


def test_scoped_policy_initializes_the_shared_net_generator():
    from lumen_studio_scoped import policy
    torch.manual_seed(3)
    host = FakeTransformer()
    adapter = ParticleAdapter(host, joint2=True)
    critic = native_joint2_critic(4)
    options = dict(seed=5)
    receipt = policy.initialize("anima", adapter, critic,
        construction=policy.Construction("fresh", "toy", policy.hashlib.sha256(policy.canonical(options).encode()).hexdigest()),
        options=options, seed=5, source_identity=dict(repo="anima"), particles=adapter.particles)
    roles = {row["name"]: row["role"] for row in receipt["parameter_policies"]}
    assert roles["adapter.particles"] == "declared-bank-R2"
    assert all(role == "declared-host-scale-down-QR" for name, role in roles.items() if name.endswith(".down.weight"))
    assert all(role == "protected-zero-UP" for name, role in roles.items() if name.endswith(".up.weight"))
    assert all(role == "constructor-law-KEEP" for name, role in roles.items() if name.startswith("adapter.net."))
    assert not any(torch.count_nonzero(b.up.weight) for b in adapter.branches)


def test_joint2_game_accepts_the_product_backend_shape():
    """The scoped trainer exposes AdapterParameters as the network and the adapter as ``slider``."""
    from particle_sliders.backends import AdapterParameters
    from particle_sliders.joint2_game import Joint2Game

    torch.manual_seed(4)
    host = FakeTransformer()
    adapter = ParticleAdapter(host, joint2=True)
    mixer = Mixer(host)
    mixer.add("fresh", adapter)
    network = AdapterParameters(adapter.named_parameters(), lambda scale: mixer.scales({"fresh": scale}))
    xs = [torch.randn(1, 8) for _ in range(4)]
    with torch.no_grad():
        neutral = torch.cat([host(x) for x in xs])
    target = neutral + 0.1

    class Backend:
        def __init__(self):
            self.network, self.particles, self.slider = network, adapter.particles, adapter

        def metadata(self):
            return {"format": JOINT2_FORMAT}

        def generated(self, row):
            with network.scaled(1.):
                return host(row.row["x"]).float()

    rows = [Row({"x": x}, t.unsqueeze(0), n.unsqueeze(0)) for x, t, n in zip(xs, target, neutral)]
    critic = JointComparatorCritic(8, channel_axis=1)
    try:
        game = Joint2Game(Backend(), rows, critic, conditions=pair_condition(target, neutral),
                          particles=adapter.particles, response_domain="continuous_vector",
                          optimizer_dense_profile="recipe", batch_size=2, total_steps=2, seed=4)
        assert game.signature["formulation"] == geometry("joint2")
        metrics = game.step()
        assert game.completed_steps == 1 and all(torch.isfinite(torch.tensor(v)) for v in metrics.values()
                                                 if isinstance(v, float))
        assert any(torch.count_nonzero(b.up.weight) for b in adapter.branches)
    finally:
        mixer.close()
