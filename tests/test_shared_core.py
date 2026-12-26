"""The product trains the shared winning stamp and pins particle-sliders-core.

The live stamp is the joint2 winner (particle-joint2-r16-v1). The routed
rank-8 game keeps the retired soft-min joint record it was built against; the
historical gmix cohort stays pinned in requirements-legacy.txt /
core-legacy.lock.json and its critic remains importable for released checkpoints.
"""
import json
from pathlib import Path

import torch

import particle_sliders.reference as shared_reference
from particle_sliders import fit_routed_down, winning_formulation
from lumen_studio.game import STAMP, TRAINING_CONFIG
from lumen_studio.provenance import runtime_source
from lumen_studio.vendor import reference

ROOT = Path(__file__).resolve().parents[1]
PIN = (
    "particle-sliders-core @ git+https://github.com/HyperGAN/particle-sliders.git@"
    "a119ca1ecd3d5d6c437065839d22739b04f2f4d8#subdirectory=packages/particle-sliders-core"
)


def test_winning_formulation_is_joint2_and_pinned():
    from particle_sliders.formulation import joint_softmin_formulation
    winner = winning_formulation()
    assert winner.architecture_id == "joint2"
    assert winner.formulation_id == "particle-joint2-r16-v1"
    core = json.loads((ROOT / "core.lock.json").read_text())
    assert (core["architecture_id"], core["formulation_id"]) == (winner.architecture_id, winner.formulation_id)
    stamp = joint_softmin_formulation()
    assert stamp.architecture_id == "joint"
    assert stamp.formulation_id == "particle-joint-1600-v1"
    assert stamp.spec["noise_hold_ratio"] == 1.3
    assert PIN in (ROOT / "requirements-legacy.txt").read_text()
    assert "concept-slider-core" not in (ROOT / "requirements-legacy.txt").read_text()
    lock = json.loads((ROOT / "core-legacy.lock.json").read_text())
    assert lock["repository"] == "https://github.com/HyperGAN/particle-sliders"
    assert lock["commit"] == "a119ca1ecd3d5d6c437065839d22739b04f2f4d8"
    assert "files" not in lock
    stamp.require(TRAINING_CONFIG)
    assert TRAINING_CONFIG["g_lr"] == 2e-5
    assert STAMP.formulation_id == stamp.formulation_id and STAMP.as_dict() == stamp.as_dict()
    assert reference.RoutedMLP.__module__ == "particle_sliders.reference"
    assert reference.GlobalMixErrorCritic.__module__ == "particle_sliders.reference"
    hashed = runtime_source("vendor/reference.py")
    assert hashed.resolve() == Path(shared_reference.__file__).resolve()
    released = json.loads((ROOT / "configs/anima/released-identity.json").read_text())
    assert released["model"] == "circlestone-labs/Anima:turbo-v1.1"


def test_published_checkpoint_identity_remains_loadable():
    from lumen_studio.provenance import checkpoint_identity_accepted, released_identity
    released = released_identity()
    current = dict(released, runtime_sha256="particle-sliders-runtime")
    assert checkpoint_identity_accepted(released, current)
    assert checkpoint_identity_accepted(current, current)
    assert not checkpoint_identity_accepted(dict(released, model="other"), current)


def test_particle_gan_upgrade_keeps_portable_raw_identity_directional(tmp_path):
    import pytest
    from lumen_studio.contracts import file_hash
    from lumen_studio.provenance import cache_runtime_compatibility, checkpoint_identity_accepted, released_identity

    # The 0.16 -> 0.17 trainer-lock transition. The joint2 core pin moved the
    # current lock past it, so the rule is checked at its recorded lock hash.
    current = dict(released_identity(), environment_sha256="c423e4644cc07109e59082b8a435aef2e49e7c80d260f88335fb4085b9fa9f3f")
    previous = dict(current, environment_sha256="7fcb34ddfcf58aa2289867ed7cb638bb82cd37685fcdaecec2bb2bab28f86729")
    assert file_hash(ROOT / "configs/anima/requirements.lock") != current["environment_sha256"]
    assert checkpoint_identity_accepted(previous, current)
    assert not checkpoint_identity_accepted(current, previous)
    for key in current:
        assert not checkpoint_identity_accepted(dict(previous, **{key: "changed"}), current)
    with pytest.raises(ValueError, match="Cached teacher runtime differs"):
        cache_runtime_compatibility(tmp_path, previous, current, "unchanged-cache")


def test_particle_gan_upgrade_rack_certificates_bind_native_format_and_runtime():
    from lumen_studio.contracts import digest, file_hash
    from lumen_studio.particle_merge import rack_identity_accepted

    sources = ('runtime.py', 'backends/anima.py', 'contracts.py', 'particles.py', 'vendor/reference.py')
    runtime = digest({name: file_hash(runtime_source(name)) for name in sources})
    environment = file_hash(ROOT / 'configs/anima/requirements.lock')
    data = json.loads((ROOT / 'configs/anima/rack-inference-joint2.json').read_text())
    replay = json.loads((ROOT / 'configs/anima/hypergan-replay.json').read_text())
    assert data['current_core'] == replay['recorded_core']
    assert replay['current_core'] == json.loads((ROOT / 'core.lock.json').read_text())['commit']
    for profile in data['profiles']:
        target = dict(profile['current'], runtime_sha256=runtime, environment_sha256=environment)
        meta = dict(model_identity=profile['source'], format=profile['format'])
        assert rack_identity_accepted(meta, profile['current'])
        assert rack_identity_accepted(meta, target)
        assert not rack_identity_accepted(dict(meta, format='unverified'), target)
        assert not rack_identity_accepted(meta, dict(target, runtime_sha256='modified'))
        assert not rack_identity_accepted(meta, dict(target, sha256='other-weights'))


def test_hypergan_upgrade_has_a_directional_raw_only_inference_boundary(tmp_path):
    import pytest
    from lumen_studio.contracts import digest, file_hash
    from lumen_studio.provenance import cache_runtime_compatibility, checkpoint_identity_accepted

    replay = json.loads((ROOT / 'configs/anima/hypergan-replay.json').read_text())
    assert replay['current_environment'] == file_hash(ROOT / 'configs/anima/requirements.lock')
    assert replay['prior_environments'] == {
        '4ff9f391cd52c5363474f9e67df27ddf86ef0a8bc17e09acb96ef9cf706f1054': '34a7273c172cf4d6c3863c7e17137f876519c755',
        '62fa29120d67928ee1e954517f6e49fddfb7f508642bb93e195ad39bbe8039dd': '2ce2b835e326b48d1316dfcc4a9b628a7d84e82c',
        '8fd5034ed60e8087380b8c66ae97b1d8f9287d021a06205f6db51c0ff2d66f9a': 'f5fbe3403a881c7be3838f42864c2d2918af8b8c',
        'da945922f477ea374f4314d9e7da7f4ce74712ea92ed7ade8f83447d6e3adb68': '62a5a721abc6777cdfdaeeeb653cc2c13b951c6f',
        'dacfe1cf611fefd29c4f8ec807cb8e6449d7e47cacb28b6631d24882dfbcf46b': 'a1ab4166d6078fa08e5438cf2d18b1392e951bff',
        'd09c427be578f3bf06ab889c226c968ab063524189a2671ff899f2029cc5a62f': 'cde2321dcf765a06d206446982113e1dcb56fc3c',
        '10fb3c3620f98243efa7878293abe16e06693cc9572c4001c0e1c92e6038072c': '9e3a89867cf98109c0cc8e8ef7800449697bfdd9',
        'e887ed5f78e97b7c8bcd7a60c0826f246f0521b4b730a9d3d0d2ca45e3a12b93': '8bacfe28b16e4d49e7ef513d513efd8b486c27bf',
        'c869521a3a4d1064346a16844c68dd973cbae045e2f68c34cfc23a79c2bffd0c': '9700a8efb031fb0f52380578ab9a4ec8e9c1393a',
        'd288ffeb50c21f9934d17ea4835d3a5b354b8d2eba45b6e22141fb6c131c6b63': '2f07578a628c9c6a0d2349a3dc0140dea6642af2',
        'd783a8cd31ff93922f2d17e2d56d2ef3dff5323ad447e0cb17c7628b217d224e': 'e61aea24da8bbc427b04c779f0d628afd45303ed',
    }
    assert set(replay['models']) == {'anima:non-turbo', 'circlestone-labs/Anima:turbo-v1.1'}
    for model, profile in replay['models'].items():
        files = ['runtime.py', 'backends/anima.py', 'contracts.py', 'particles.py', 'vendor/reference.py']
        if model == 'anima:non-turbo':
            files += ['backends/regular.py', 'model_profiles.py']
        assert profile['current_runtime'] == digest({f: file_hash(runtime_source(f)) for f in files})
        old = dict(identity_schema='portable-model-v1', model=model, sha256='a' * 64,
                   environment_sha256=replay['recorded_environment'], runtime_sha256=profile['recorded_runtime'])
        new = dict(old, environment_sha256=replay['current_environment'], runtime_sha256=profile['current_runtime'])
        sources = [old] + [dict(new, environment_sha256=stamp) for stamp in replay['prior_environments']]
        for source in sources:
            assert checkpoint_identity_accepted(source, new)
            assert not checkpoint_identity_accepted(new, source)
            for key in new:
                assert not checkpoint_identity_accepted(source, dict(new, **{key: 'changed'}))
                assert not checkpoint_identity_accepted(dict(source, **{key: 'changed'}), new)
            with pytest.raises(ValueError, match='Cached teacher runtime differs'):
                cache_runtime_compatibility(tmp_path, source, new, 'f')


def test_released_inference_accepts_only_the_validated_pop_runtime(tmp_path):
    import pytest
    from lumen_studio.provenance import (
        cache_runtime_compatibility, checkpoint_identity_accepted, released_identity,
    )
    released = released_identity()
    deployed = dict(released,
        environment_sha256="74c6c1ec0a5cf3e6f8ca33755efd21a2a7c6448270430cb2032aef11176e8a29",
        runtime_sha256="79a45d5209f7b533fca589b1833f960a9f30c41b043e0709c86404f6f04bc917")
    assert checkpoint_identity_accepted(released, deployed)
    for key in released:
        assert not checkpoint_identity_accepted(dict(released, **{key: "changed"}), deployed)
        assert not checkpoint_identity_accepted(released, dict(deployed, **{key: "changed"}))
    assert not checkpoint_identity_accepted(deployed, released)
    with pytest.raises(ValueError, match="Cached teacher runtime differs"):
        cache_runtime_compatibility(tmp_path, released, deployed, "untested-cache")


def test_shared_fitting_is_exact_original_recipe():
    torch.manual_seed(817)
    torch.set_num_threads(1)
    for rows, width in ((24, 48), (64, 12)):
        x, y = torch.randn(rows, width), torch.randn(rows, 8)
        gram = x @ x.T
        ridge = 1e-2 * gram.diag().mean().clamp_min(1e-8)
        gram.diagonal().add_(ridge)
        expected = torch.linalg.solve(gram, y).T @ x
        actual, actual_ridge = fit_routed_down(x, y)
        assert torch.equal(actual, expected)
        assert torch.equal(actual_ridge, ridge)


def test_deltamix_dependency_refresh_accepts_only_the_verified_inference_pair():
    from lumen_studio.provenance import checkpoint_identity_accepted

    old = dict(model="anima:non-turbo", identity_schema="portable-model-v1",
               sha256="0cfb263dd1f704750c94745fd8017df93e4fc653c290f5c058956c14264af9be",
               runtime_sha256="9d196528ed92dd484d5952f41959c9a9ff1246a45c89fd37ebbe137101e789e4",
               environment_sha256="40fb3a395a134f4c27aca587a1606a583f364f5d8e8f19ed4554b5fc785f7464")
    refreshed = dict(old, environment_sha256="719284855a0b25820fba4303b85bfd6fe0cf573f2d0f708e6503af2d68b609bd")
    assert checkpoint_identity_accepted(old, refreshed)
    assert not checkpoint_identity_accepted(refreshed, old)
    for key in old:
        assert not checkpoint_identity_accepted(old, dict(refreshed, **{key: "changed"}))
