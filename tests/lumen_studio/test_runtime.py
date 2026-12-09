import json
import sys
from types import SimpleNamespace

import pytest
import torch

from lumen_studio import provenance
from lumen_studio.backends.anima import TurboRuntime
from lumen_studio.model_profiles import REGULAR_MODEL, TURBO_MODEL, load_runtime, non_turbo
from lumen_studio.particles import Mixer
from lumen_studio.provenance import cache_runtime_compatibility


@pytest.mark.parametrize("model", [TURBO_MODEL, REGULAR_MODEL])
def test_environment_opt_out_still_checks_model_hashes(tmp_path, monkeypatch, model):
    lock = tmp_path / "configs/anima/requirements.lock"
    lock.parent.mkdir(parents=True)
    lock.write_text("annotated-doc==0.0.5\n")
    monkeypatch.setattr(provenance, "ROOT", tmp_path)
    monkeypatch.setattr(provenance.importlib.metadata, "distribution",
                        lambda name: SimpleNamespace(version="0.0.7"))
    monkeypatch.setitem(sys.modules, "diffusers",
                        SimpleNamespace(ModularPipeline=object, AnimaModularPipeline=object))
    (tmp_path / "weights").write_bytes(b"different bytes")
    model_lock = dict(model=model, files={"weights": "a" * 64})
    if model == REGULAR_MODEL:
        model_lock["sampling"] = vars(non_turbo())
    (tmp_path / "anima-lock.json").write_text(json.dumps(model_lock))

    monkeypatch.delenv("ANIMA_VERIFY_ENVIRONMENT", raising=False)
    with pytest.raises(ValueError, match="Pinned environment mismatch: annotated-doc 0.0.7"):
        load_runtime(tmp_path, device="cpu")

    monkeypatch.setenv("ANIMA_VERIFY_ENVIRONMENT", "0")
    with pytest.raises(ValueError, match="Model file hash mismatch: weights"):
        load_runtime(tmp_path, device="cpu")


@pytest.mark.parametrize("batch", [1, 2, 4])
def test_anima_runtime_supplies_singleton_mask_to_broadcasting_transformer(batch):
    runtime = TurboRuntime.__new__(TurboRuntime)
    runtime.device = torch.device("cpu")
    runtime.dtype = torch.bfloat16
    runtime.scale = 8
    runtime.pipe = SimpleNamespace(scheduler=SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1000)))
    def transformer(hidden_states, padding_mask, timestep, encoder_hidden_states, return_dict):
        # Match the pinned Cosmos operation that failed on the real model.
        mask = torch.nn.functional.interpolate(padding_mask, size=hidden_states.shape[-2:])
        joined = torch.cat([hidden_states, mask.unsqueeze(2).repeat(batch, 1, 1, 1, 1)], dim=1)
        assert joined.shape == (batch, 5, 1, 2, 2)
        assert timestep.shape == (batch,) and encoder_hidden_states.shape[0] == batch
        return (hidden_states,)
    runtime.transformer = transformer
    runtime.mixer = Mixer(transformer)
    latent = torch.randn(batch, 4, 1, 2, 2)
    value = runtime.predict(latent, torch.linspace(1000, 300, batch), torch.ones(batch, 3, 4))
    assert torch.equal(value, latent.to(torch.bfloat16).float())


def test_cache_compatibility_requires_bound_exact_teacher_evidence(tmp_path):
    before = dict(model="test", sha256="weights", runtime_sha256="old", environment_sha256="env")
    after = dict(before, runtime_sha256="new")
    assert cache_runtime_compatibility(None, before, before, "cache") is None
    with pytest.raises(ValueError, match="no compatibility"):
        cache_runtime_compatibility(tmp_path, before, after, "cache")
    proof = dict(before=before, after=after, passed=True, purpose="single-image-teacher-cache-reuse", single_image_max_abs=0,
                 positions=list(range(10)), batch_sizes=[1,2,4], cache_fingerprints=["cache"])
    path = tmp_path / 'runtime-compatibility.json'
    path.write_text(json.dumps(proof))
    assert len(cache_runtime_compatibility(tmp_path, before, after, "cache")) == 64
    with pytest.raises(ValueError, match="does not cover"):
        cache_runtime_compatibility(tmp_path, before, after, "other-cache")
    with pytest.raises(ValueError, match="does not cover"):
        cache_runtime_compatibility(tmp_path, before, dict(after, sha256="changed"), "cache")
    proof['single_image_max_abs'] = .001
    path.write_text(json.dumps(proof))
    with pytest.raises(ValueError, match="does not cover"):
        cache_runtime_compatibility(tmp_path, before, after, "cache")
