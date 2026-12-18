"""comfy_attach on real joint2 exports and small CPU projections (needs torch; not a GPU render).

Modelled on sliders.ntcai.xyz's integrations/comfyui_particle_sliders/tests/test_anima.py:
the ComfyUI wrapper must match the Studio Mixer exactly on every projection.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lumen_studio.particles")
pytest.importorskip("particle_io")
pytest.importorskip("particle_sliders.sampling")

from anima_particle_sliders import header  # noqa: E402
from anima_particle_sliders.sampler import AnimaNonTurboSampler, AnimaSampler  # noqa: E402
from particle_sliders.sampling import RequestError  # noqa: E402
from particle_sliders.sampling.rack import RackLeaf, file_sha256  # noqa: E402

COMFY = [("to_q", "q_proj"), ("to_k", "k_proj"), ("to_v", "v_proj"), ("to_out.0", "output_proj")]


class Anima:
    def __init__(self, depth, comfy):
        self.blocks = range(depth)
        self._comfy = comfy

    def named_modules(self):
        return self._comfy.items()


class Model:
    def __init__(self, transformer):
        self.model = SimpleNamespace(diffusion_model=transformer)
        self.model_options = {}

    def clone(self):
        clone = Model(self.model.diffusion_model)
        clone.model_options = self.model_options.copy()
        return clone

    def set_model_unet_function_wrapper(self, wrapper):
        self.model_options["model_function_wrapper"] = wrapper


def build(tmp_path, base_model, depth, names=("happy", "light")):
    from lumen_studio.particles import ParticleAdapter

    native, comfy = {}, {}
    norm = torch.nn.RMSNorm(4, eps=1e-6)
    comfy["blocks.0.cross_attn.k_norm"] = norm
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(735)
        for i in range(depth):
            for slot, attention in [(1, "self_attn"), (2, "cross_attn")]:
                for src, dst in COMFY:
                    module = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
                    native[f"transformer_blocks.{i}.attn{slot}.{src}"] = module
                    comfy[f"blocks.{i}.{attention}.{dst}"] = module
        runtime = SimpleNamespace(transformer=SimpleNamespace(named_modules=native.items), device="cpu",
                                  identity={"model": base_model})
        paths = []
        for name in names:
            path = tmp_path / f"{name}.safetensors"
            adapter = ParticleAdapter(runtime.transformer, joint2=True)
            for branch in adapter.branches:
                torch.nn.init.normal_(branch.up.weight)
            adapter.export(path, model_identity=runtime.identity, normalization={"response_scale": 1},
                           manifest_hash="0" * 64, step=448)
            paths.append(path)
        x = torch.randn(2, 4, dtype=torch.bfloat16)
    return SimpleNamespace(native=native, norm=norm, runtime=runtime, paths=paths, x=x,
                           model=Model(Anima(depth, comfy)))


def leaf(path, dose):
    return RackLeaf(Path(path), file_sha256(path), dose, 1.0, False, Path(path).stem)


def project(env, x):
    return torch.stack([layer(x) for layer in env.native.values()])


def studio(env, entries):
    from lumen_studio.particle_merge import load_for_runtime
    from lumen_studio.particles import Mixer

    mixer = Mixer(env.runtime.transformer)
    try:
        for i, (path, dose) in enumerate(entries):
            mixer.add(f"s{i}", load_for_runtime(env.runtime, path))
        with mixer.scales({f"s{i}": dose for i, (_, dose) in enumerate(entries)}):
            return project(env, env.x)
    finally:
        mixer.close()


def call(env, model, groups=None):
    wrapper = model.model_options["model_function_wrapper"]
    arguments = {"input": env.x, "timestep": 1, "c": {}}
    if groups is not None:
        arguments["cond_or_uncond"] = groups
    return wrapper(lambda x, timestep: project(env, x), arguments)


def test_turbo_attach_matches_the_studio_mixer_and_leaves_the_model_alone(tmp_path):
    env = build(tmp_path, header.TURBO_MODEL, header.TURBO_DEPTH)
    baseline = project(env, env.x)
    a, b = env.paths
    expected = studio(env, [(a, -0.4), (b, 3.65625)])
    assert not torch.equal(expected, baseline)
    sampler = AnimaSampler()
    first = sampler.comfy_attach(env.model, (leaf(a, -0.4),))
    both = sampler.comfy_attach(first, (leaf(b, 3.65625),))  # chained attaches combine
    assert not env.model.model_options
    assert len(both.model_options["model_function_wrapper"].entries) == 2
    torch.testing.assert_close(call(env, both), expected, rtol=0, atol=0)
    assert torch.equal(project(env, env.x), baseline)
    assert not any(layer._forward_hooks for layer in env.native.values())
    assert env.norm.eps == 1e-6
    cancelled = sampler.comfy_attach(both, (leaf(a, 0.4), leaf(b, -3.65625)))
    assert "model_function_wrapper" not in cancelled.model_options


def test_attach_refuses_another_base(tmp_path):
    env = build(tmp_path, header.TURBO_MODEL, header.TURBO_DEPTH, names=("happy",))
    with pytest.raises(RequestError):
        AnimaNonTurboSampler().comfy_attach(env.model, (leaf(env.paths[0], 1.0),))


def test_non_turbo_attach_edits_only_the_conditional_rows(tmp_path):
    env = build(tmp_path, header.REGULAR_MODEL, 2)
    a, b = env.paths
    baseline = project(env, env.x)
    expected = studio(env, [(a, 0.7), (b, -1.25)])
    model = AnimaNonTurboSampler().comfy_attach(env.model, (leaf(a, 0.7), leaf(b, -1.25)))
    mixed = call(env, model, groups=[1, 0])  # row 0 unconditional, row 1 conditional
    torch.testing.assert_close(mixed[:, 0], baseline[:, 0], rtol=0, atol=0)
    torch.testing.assert_close(mixed[:, 1], expected[:, 1], rtol=0, atol=0)
    torch.testing.assert_close(call(env, model, groups=[1]), baseline, rtol=0, atol=0)
    torch.testing.assert_close(call(env, model, groups=[0]), expected, rtol=0, atol=0)
    assert not any(layer._forward_hooks for layer in env.native.values())
