"""CPU software checks on a small random denoiser and synthetic teachers."""
import json
from pathlib import Path

import pytest
import torch
from hypergan import backend

from lumen_studio.comparison import ARCHITECTURES, BASE, V2, ComparisonCritic, PairedFormCritic
from lumen_studio.particles import ParticleAdapter
from lumen_studio_scoped import open_training, open_inference
from test_explicit_scoped import arguments, cache_fixture, runtime_fixture


@pytest.mark.skipif(backend.version() != "0.18.0", reason="paired trainer uses the current installation")
@pytest.mark.parametrize(("architecture", "sn"), [(BASE, None), (V2, None), (V2, True), (V2, False)])
def test_fresh_resume_and_raw_load(tmp_path, architecture, sn):
    runtime = runtime_fixture()
    cache = cache_fixture(tmp_path / "cache", runtime)
    args = arguments(runtime, cache, tmp_path / "fresh")
    args.update(architecture=architecture, preset="unified_v20")
    if sn is not None:
        args.update(paired_spectral_norm=sn, sigma=0.15)
    owner = open_training(**args)
    try:
        spec = ARCHITECTURES[architecture]
        assert owner.step == 0 and owner.game.recipe.ema_decay == 0
        assert owner.game.prior.z is owner.adapter.particles
        assert owner.adapter.particles.shape == (spec.particles, 4)
        for branch in owner.adapter.branches:
            assert branch.down.out_features == spec.rank and branch.routed.net[0].out_features == spec.branch_width
            assert torch.count_nonzero(branch.up.weight) == 0
        if sn is None:
            assert owner.game.critic.mix.out_features == spec.critic_tokens * spec.critic_width
        else:
            assert owner.options["geometry"]["spectral_norm"] is sn and owner.game.sigma == .15
            assert all(hasattr(layer, "weight_orig") == sn for layer in owner.game.critic.enc[::2])
            indices = torch.tensor([1, 0, 1])
            expected = [torch.cat([r.target.flatten(), r.neutral.flatten()]) for r in
                        (owner.responses[i] for i in indices.tolist())]
            torch.testing.assert_close(owner.game.rows.conditions(indices), torch.stack(expected))
        prepared = owner.game.rows[0]
        native = owner.responses[0]
        torch.testing.assert_close(prepared.target.unsqueeze(2), native.target)
        torch.testing.assert_close(prepared.neutral.unsqueeze(2), native.neutral)
        assert native.row.latent.shape == prepared.row.latent.shape and native.row.latent.ndim == 5
        assert owner.game.response_shape == prepared.target.shape and prepared.target.ndim == 4
        metrics = owner.update()
        assert metrics["step"] == 1 and all(torch.isfinite(torch.tensor(metrics[k])) for k in ("g_loss", "d_pen"))
        full, raw = owner.save(), owner.export(tmp_path / "updated.safetensors")
    finally:
        owner.close()
    owner = open_training(**(args | dict(mode="resume", directory=tmp_path / "resume", resume=full)))
    assert owner.update()["step"] == 2
    owner.close()
    with pytest.raises(ValueError, match="FULL options"):
        open_training(**(args | dict(mode="resume", directory=tmp_path / "wrong", resume=full,
                                     architecture=V2 if architecture == BASE else BASE, paired_spectral_norm=None)))
    owner = open_inference(runtime, "finalform", raw=raw)
    owner.close()
    adapter = ParticleAdapter.for_export(runtime.transformer, raw.path)
    adapter.load_export(raw.path, model_identity=runtime.identity)
    assert adapter.branches[0].down.out_features == spec.rank


def test_local_critic_averages_scores_over_native_sites():
    critic = ComparisonCritic(V2, (1, 5, 1, 3, 2))
    field = torch.randn(2, 5, 1, 3, 2, requires_grad=True)
    score = critic(field, None)
    separate = [critic(field[:, :, :, y:y+1, x:x+1], None) for y in range(3) for x in range(2)]
    torch.testing.assert_close(score, torch.stack(separate).mean(0))
    grad, = torch.autograd.grad(score.sum(), field, create_graph=True)
    assert torch.isfinite(torch.autograd.grad(grad.square().sum(), field)[0]).all()


def test_prepare_once_and_bind_disjoint_runs(tmp_path, monkeypatch):
    product = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(product / "research/vibe-regime"))
    import comparison_inputs as inputs
    spec = inputs.catalog_spec(product)
    groups = [set(row["id"] for row in spec[group])
              for group in ("teaching", "watched", "search", "ranking", "confirmation")]
    assert sum(map(len, groups)) == len(set.union(*groups))
    calls = []
    def prepare(directory):
        calls.append(directory)
        for f in inputs.FILES:
            path = directory / f
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(spec if f == "spec.json" else {}))
    for architecture in (BASE, V2):
        run = tmp_path / architecture
        run.mkdir()
        directory, identity = inputs.shared_inputs(tmp_path / "inputs", {"seed": 1}, prepare)
        inputs.bind_inputs(run, directory, identity, architecture)
    assert len(calls) == 1
    assert (tmp_path / BASE / "targets").samefile(tmp_path / V2 / "targets")
    (calls[0] / "targets/index.json").write_text('{"changed": true}')
    with pytest.raises(ValueError, match="Frozen comparison inputs"):
        inputs.shared_inputs(tmp_path / "inputs", {"seed": 1}, prepare)




def test_cross_volume_materializer_reuses_only_an_exact_prepared_receipt(tmp_path, monkeypatch):
    product = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(product / "research/vibe-regime"))
    import comparison_inputs as inputs
    current = inputs.file_hash(Path(inputs.__file__))
    previous = inputs.previous_materializer(current)
    assert previous and inputs.previous_materializer("other-revision") is None
    original = dict(panels=previous, vibe="light changes")
    def prepare(root):
        for f in inputs.FILES:
            p = root / f
            p.parent.mkdir(exist_ok=True)
            inputs.atomic_json(p, {})
    directory, identity = inputs.shared_inputs(tmp_path, original, prepare)
    def forbidden(_):
        pytest.fail("Repeated teacher or target preparation")
    assert inputs.shared_inputs(tmp_path, dict(original, panels=current), forbidden) == (directory, identity)
    other, _ = inputs.shared_inputs(tmp_path, dict(panels=current, vibe="gravity"), prepare)
    assert other != directory
    (directory / "teachers.json").write_text('{"changed": true}')
    with pytest.raises(ValueError, match="original receipt"):
        inputs.shared_inputs(tmp_path, dict(original, panels=current), forbidden)


def test_frozen_render_can_be_bound_across_filesystems(tmp_path, monkeypatch):
    import errno
    product = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(product / "research/vibe-regime"))
    import comparison_inputs as inputs

    shared = tmp_path / "shared"
    image = shared / "images/scene/image.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"frozen scene")
    reference = dict(path=str(image), sha256=inputs.file_hash(image))
    inputs.atomic_json(image.with_name("render.json"), {"image": reference})
    for name in ("spec.json", "teachers.json", "comparison-panels.json", "targets/index.json"):
        path = shared / name
        path.parent.mkdir(exist_ok=True)
        inputs.atomic_json(path, {})
    run = tmp_path / "job"
    run.mkdir()
    def other_device(*args):
        raise OSError(errno.EXDEV, "cross-device link")
    monkeypatch.setattr(inputs.os, "link", other_device)
    inputs.bind_inputs(run, shared, "input-digest", V2)
    inputs.bind_inputs(run, shared, "input-digest", V2)
    local = run / "images/scene/image.png"
    assert inputs.file_hash(local) == reference["sha256"]
    assert inputs.read(local.with_name("render.json"))["image"]["path"] == str(local)
    local.write_bytes(b"changed after transfer")
    with pytest.raises(ValueError, match="Job render differs"):
        inputs.bind_inputs(run, shared, "input-digest", V2)


def test_exported_rank8_retains_top_singular_directions_and_native_gain():
    from release_tools.distill import rank8_factors
    up = torch.diag(torch.arange(16, 0, -1).float())
    left, right = rank8_factors(up, torch.eye(16))
    expected = up * .5
    expected[8:] = 0
    assert left.shape == (16, 8) and right.shape == (8, 16)
    torch.testing.assert_close(left @ right, expected)


@pytest.mark.skipif(backend.version() != "0.18.0", reason="paired trainer uses the current installation")
def test_large_image_penalty_sees_the_single_native_frame():
    from particle_sliders.backends import PreparedResponse
    from lumen_studio_scoped.training import ImageFieldRows

    # The release selects a separable 4D probe only above 8192 elements per image.
    field = torch.randn(1, 16, 1, 32, 32)

    class Rows(list):
        response_shape = field.shape

    images = ImageFieldRows(Rows([PreparedResponse(None, field, -field)]))
    target = images[0].target
    assert target.shape == images.response_shape == (1, 16, 32, 32)
    torch.testing.assert_close(target.unsqueeze(2), field)
    critic = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(target[0].numel(), 1))
    recipe = backend.recipe('unified_v20', batch_size=2, ema_decay=0.0)
    _, _, _, penalty, _ = backend.training_components(recipe, torch.nn.Linear(2, 2), critic, None)
    batch = torch.cat((target, -target))
    assert torch.isfinite(penalty(critic, batch, -batch)).all()


@pytest.mark.parametrize("sn", [True, False])
def test_pair_encoder_common_noise_at_each_site(sn):
    torch.manual_seed(3)
    critic = PairedFormCritic(3, 2., spectral_norm=sn).double()
    target, neutral, generated, noise = torch.randn(4, 2, 3, 4, 5, dtype=torch.float64)
    generated.requires_grad_()
    cond = torch.cat([target.flatten(1), neutral.flatten(1)], dim=1)
    with torch.no_grad():
        critic(noise, cond)  # Initialize the SN power vectors before freezing them for parity.
    critic.eval()

    def reference(pair):
        # Toy ordering groups the channels of each position before scoring the pair.
        sites = [critic.enc(torch.cat((pair[:, :, y, x], neutral[:, :, y, x]), dim=-1))
                 for y in range(4) for x in range(5)]
        return torch.stack(sites).mean(0).squeeze(1)
    real = noise * .15
    expected = reference(target + 2 * real) - reference(target)
    torch.testing.assert_close(critic(real, cond), expected)
    fake = real + (generated - target) / 2
    score = critic(fake, cond)
    torch.testing.assert_close(score, reference(generated + 2 * real) - reference(target))
    assert torch.autograd.grad(score.sum(), generated)[0].abs().sum() > 0
