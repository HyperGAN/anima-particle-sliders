"""Small CPU integration cases. No pretrained model or image-quality claims."""

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from lumen_studio import export_v2 as export
from lumen_studio.contracts import atomic_json, digest, file_hash
from lumen_studio.model_profiles import TURBO, non_turbo
from lumen_studio.particles import Mixer, ParticleAdapter
from lumen_studio.study import cli
from lumen_studio.study.outputs import read
from lumen_studio_scoped import PROFILE, policy
from lumen_studio_scoped.training import RAW_SCHEMA, file_pin
from release_tools import distill


class TinyTrainingCache:
    def __init__(self, runtime, rows, steps):
        identity = dict(model=runtime.identity, variation="glass", split="train", steps=steps,
                        manifest_sha256="a" * 64)
        shards = [dict(row=i, count=steps * 2) for i in range(len(rows))]
        self.index = dict(identity=identity, shards=shards, fingerprint=digest(identity))
        self.rows, self.steps = rows, steps

    def __getitem__(self, index):
        group, pos = divmod(index, self.steps * 2)
        return dict(self.rows[group], trajectory="neutral" if pos < self.steps else "positive",
                    position=pos, step_index=pos % self.steps, timestep=pos % self.steps)


@torch.no_grad()
def checkpoint(root, monkeypatch, *, steps=10, exact=False):
    """Use the real Joint2 hooks, native format, parent checks and installed calibrator.

    An in-memory attachment owns the tiny projection instead of a pinned production
    denoiser. This synthetic fixture has no scheduler, GPU lease or training process.
    """
    device = torch.device("cpu")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(127)
        model = torch.nn.Module()
        model.to_q = torch.nn.Linear(24, 24, bias=False)
        model.requires_grad_(False).eval()
        adapter = ParticleAdapter(model, joint2=True)
        adapter.branches[0].up.weight.normal_(0, .1)
        mixer = Mixer(model)
        rt = SimpleNamespace(identity=dict(model="tiny CPU"), transformer=model, device=device,
                             mixer=mixer, predict=lambda latent, timestep, embedding: model.to_q(latent))
        mixer.add("train", adapter)
        rows = []
        for i in range(8):
            x = torch.randn(1, 12, 24)
            neutral = model.to_q(x)
            with mixer.scales({"train": 1.}):
                target = model.to_q(x)
            if not exact:
                target[..., 12:] = neutral[..., 12:]
            rows.append(dict(latent=x, neutral=neutral, positive=target,
                             embedding=torch.zeros(1), row=dict(neutral=f"object {i}")))
        mixer.close()
        cache = TinyTrainingCache(rt, rows, steps)
        path = root / "run" / "RAW000004.safetensors"
        adapter.export(path, model_identity=rt.identity, step=4, manifest_hash="a" * 64,
                       normalization=dict(cache_fingerprint=cache.index["fingerprint"]))
    raw = asdict(file_pin(path))
    sources = dict(fixture="tiny Joint2 CPU")
    init = dict(schema=policy.SCHEMA, policy=policy.POLICIES["anima"], cohort_id="cpu", seed=127,
                source_identity=sources, completed_steps=0, restored_from=None, selection="raw", ema_decay=None)
    atomic_json(path.with_suffix(".scoped.json"), dict(
        schema=RAW_SCHEMA, profile=PROFILE, model_identity=rt.identity, cohort_id="cpu", sources=sources,
        initialization=init, options=dict(seed=127), selection="raw", ema_decay=None, completed_steps=4,
        native_RAW_sha256=raw["sha256"], cache_identity=dict(index=cache.index)))
    atomic_json(path.with_suffix(".engine.json"), dict(
        schema="anima-engine-export-v1", completed_steps=4, weights="live", sha256=raw["sha256"]))

    def attach(runtime, variation, *, raw, owner_admission):
        assert variation == "glass"
        assert owner_admission(dict(RAW=asdict(raw), model_identity=runtime.identity))
        with torch.random.fork_rng(devices=[]):
            loaded = ParticleAdapter.for_export(runtime.transformer, raw.path)
        header = loaded.load_export(raw.path, model_identity=runtime.identity)
        runtime.mixer.add(variation, loaded)
        return SimpleNamespace(adapter=loaded, native_metadata=header, close=runtime.mixer.close,
                               scaled=lambda gain: runtime.mixer.scales({variation: gain}))

    monkeypatch.setattr("lumen_studio_scoped.open_inference", attach)
    return rt, cache, raw


def test_policy_defaults_are_fresh_only(tmp_path, monkeypatch):
    monkeypatch.delenv("ANIMA_EXPORT_POLICY", raising=False)
    assert export.export_policy(tmp_path, historical=True) == "raw"
    assert not (tmp_path / "export-policy.json").exists()
    assert export.export_policy(tmp_path) == "paired-up-v2"
    assert export.export_policy(tmp_path, historical=True) == "paired-up-v2"
    monkeypatch.setenv("ANIMA_EXPORT_POLICY", "raw")
    with pytest.raises(ValueError, match="policy changed"):
        export.export_policy(tmp_path)
    assert export.export_policy(tmp_path / "control") == "raw"
    assert export.calibrated_raw(tmp_path, None, None, {"sha256": "old"}, policy="raw") == dict(raw={"sha256": "old"})
    monkeypatch.setenv("ANIMA_EXPORT_POLICY", "other")
    with pytest.raises(ValueError, match="ANIMA_EXPORT_POLICY"):
        export.export_policy(tmp_path)


@pytest.mark.parametrize("profile,exact", [(TURBO, False), (non_turbo(), False), (TURBO, True)])
def test_native_delivery_resume_publication_and_distillation(tmp_path, monkeypatch, profile, exact):
    monkeypatch.delenv("ANIMA_EXPORT_POLICY", raising=False)
    rt, cache, raw = checkpoint(tmp_path, monkeypatch, steps=profile.steps, exact=exact)
    policy = export.export_policy(tmp_path)
    rng = torch.random.get_rng_state()
    result = export.calibrated_raw(tmp_path, rt, cache, raw, policy=policy)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert not rt.mixer.handles and not rt.mixer.adapters
    report = result["export_v2"]
    assert report["status"] == ("identity" if exact else "calibrated")
    assert report["validation_groups"] == 2 and report["report"]["num_groups"] == 6
    assert report["report"]["num_examples"] + report["validation_examples"] == 32
    assert report["report"]["num_sites"] == 1
    parent, child = Path(raw["path"]), Path(result["raw"]["path"])
    assert child != parent and asdict(file_pin(parent)) == raw
    before, after = load_file(parent), load_file(child)
    assert {k for k in before if not torch.equal(before[k], after[k])} == (
        set() if exact else {"branches.0.up.weight"})
    assert (file_hash(child) == file_hash(parent)) == exact
    assert report["state_indices"][1] == 2 * profile.steps + round(2 * (profile.steps - 1) / 9)
    proof = export.verify_delivery(child, result, parent=parent)
    assert proof["teacher_training_sha256"] == raw["sha256"]
    monkeypatch.setattr("lumen_studio_scoped.open_inference", lambda *a, **k: pytest.fail("calibrated twice"))
    assert export.calibrated_raw(tmp_path, rt, cache, raw, policy=policy) == result
    with pytest.raises(ValueError, match="already calibrated"):
        export.calibrated_raw(tmp_path, rt, cache, result["raw"], policy=policy)

    # Standalone study freezes the optimizer checkpoint, but tunes only the delivery.
    atomic_json(tmp_path / "training-selection.json", dict(rates={}, raw=raw, screened=False))
    def tune(out, targets, panels, selected, screened):
        assert selected["raw"] == result["raw"] and selected["training_raw"] == raw
        return dict(alpha=.625, profile="constant", raw=selected["raw"])
    monkeypatch.setattr(cli, "tune", tune)
    args = (SimpleNamespace(root=tmp_path, runtime=rt), cache, {}, dict(budget=4, export_policy=policy), None)
    reservation = cli.choose_for_confirmation(*args)
    assert cli.choose_for_confirmation(*args) == reservation
    assert reservation["export_v2"] == report and reservation["strength"]["raw"] == result["raw"]
    assert read(tmp_path / "training-selection.json")["raw"] == raw
    setting = dict(reservation["strength"], gains=[.625] * profile.steps, sigmas=[1., 0.], status="pass")
    outcome = dict(reservation, selection="raw", ema_decay=None, strength=setting,
                   confirmation=dict(setting, mean_gain=.3))
    atomic_json(tmp_path / "outcome.json", outcome)
    assert distill.resolve_teacher(tmp_path) == (child, .625, proof)

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "research/vibe-regime"))
    import regime

    weights = regime.export_slider(tmp_path, "glass", result["raw"], .625, 4, None,
                                   dict(result, vibe="glass", alpha=.625, updates=4, strength_mode="searched"))
    published = read(tmp_path / "result.json")
    assert export.verify_delivery(weights, published, parent=parent) == proof
    assert export.verify_retained_delivery(tmp_path, weights, published, parent=parent) == proof
    # A changed calibrated file must fail even when the publication and its
    # separate receipt were left intact.
    original = child.read_bytes()
    child.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(ValueError, match="retained calibration"):
        export.verify_retained_delivery(tmp_path, weights, published, parent=parent)
    child.write_bytes(original)
    teacher, strength, lineage = distill.resolve_teacher(tmp_path)
    assert (teacher.resolve(), strength, lineage) == (weights.resolve(), .625, proof)
    with pytest.raises(ValueError, match="selected native"):
        distill.resolve_teacher(tmp_path, parent)
    loaded = distill.load_teacher(rt, teacher)
    assert torch.equal(loaded.branches[0].up.weight, after["branches.0.up.weight"])
    downs = [loaded.branches[0].down.weight.detach().clone()]
    distill.save_loras(loaded, downs, tmp_path, "glass", teacher,
                       teacher_strength=strength, teacher_proof=lineage)
    for folder, key in (("native", "to_q"), ("comfyui", "diffusion_model.q_proj")):
        with safe_open(tmp_path / folder / "glass.safetensors", framework="pt", device="cpu") as file:
            meta = file.metadata()
            assert meta["teacher_sha256"] == result["raw"]["sha256"] and meta["teacher_strength"] == "0.625"
            assert all(meta[k] == v for k, v in proof.items())
            assert file.get_tensor(key + ".alpha").item() == strength * 8
    with pytest.raises(ValueError, match="Missing Anima"):
        export.verify_delivery(weights, {"raw": result["raw"]})
    atomic_json(export.receipt_path(weights), dict(report, step=3))
    with pytest.raises(ValueError, match="retained calibration"):
        export.verify_retained_delivery(tmp_path, weights, published, parent=parent)
    with pytest.raises(ValueError, match="receipt"):
        distill.resolve_teacher(tmp_path)


def test_invalid_cache_rejected_before_derivation(tmp_path, monkeypatch):
    rt, cache, raw = checkpoint(tmp_path, monkeypatch)
    cache.index["shards"].reverse()
    with pytest.raises(ValueError, match="own training targets"):
        export.calibrated_raw(tmp_path, rt, cache, raw, policy="paired-up-v2")
    cache.index["shards"].reverse()
    cache.index["fingerprint"] = "0" * 64
    with pytest.raises(ValueError, match="own training targets"):
        export.calibrated_raw(tmp_path, rt, cache, raw, policy="paired-up-v2")
    assert not (tmp_path / "calibrated").exists()


def test_even_consistently_rehashed_router_edits_are_ineligible(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    rt, cache, raw = checkpoint(tmp_path, monkeypatch)
    delivery = export.calibrated_raw(tmp_path, rt, cache, raw, policy="paired-up-v2")
    child, parent = Path(delivery["raw"]["path"]), Path(raw["path"])
    changed = tmp_path / "unsafe.safetensors"
    state = load_file(child)
    state["particles"] += 1.
    with safe_open(str(child), framework="pt", device="cpu") as before:
        save_file(state, str(changed), metadata=before.metadata())
    receipt = export.write_receipt(changed, delivery["export_v2"])
    for kind, side in export._derived_sides(export._sides(parent), receipt).items():
        atomic_json(changed.with_suffix(f".{kind}.json"), side)
    record = dict(delivery, raw=asdict(file_pin(changed)), export_v2=receipt)
    with pytest.raises(ValueError, match="non-output projection"):
        export.verify_delivery(changed, record, parent=parent)


@pytest.mark.parametrize("profile,searched", [(TURBO, False), (non_turbo(), True)])
def test_studio_trainer_delivers_calibrated_on_and_reuses_teacher(tmp_path, monkeypatch, profile, searched):
    """Start at a small synthetic fit and exercise the real publication and scalar search routes."""
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "research/vibe-regime"))
    import regime
    from lumen_studio.study.training import arm_path

    monkeypatch.delenv("ANIMA_EXPORT_POLICY", raising=False)
    monkeypatch.setenv("ANIMA_REGIME_ALPHA_SEARCH", str(int(searched)))
    monkeypatch.setenv("ANIMA_REGIME_UPDATES", "4")
    rt, cache, raw = checkpoint(tmp_path, monkeypatch, steps=profile.steps)
    rt.sampling, rt.close = profile, lambda: None
    unit = 1 / profile.cfg
    spec = dict(vibe="glass", teaching=[])
    for group in ("watched", "search", "confirmation", "ranking"):
        spec[group] = [dict(id=group, neutral=group, seed=17, framing="wide")]
    monkeypatch.setattr("lumen_studio.model_profiles.model_profile", lambda _: profile)
    monkeypatch.setattr("lumen_studio.provenance.model_identity", lambda _: rt.identity)
    monkeypatch.setattr(regime, "open_runtime", lambda **kw: rt)
    monkeypatch.setattr(regime, "current_spec", lambda *a, **kw: spec)
    def collect(*args, **kwargs):
        teachers = dict(kept={"scene": {}})
        atomic_json(tmp_path / "teachers.json", teachers)
        return teachers

    monkeypatch.setattr(regime, "collect", collect)
    monkeypatch.setattr(regime.FrameIntegrity, "calibrate", lambda _: {"passed": True})
    monkeypatch.setattr(regime, "contact_sheet", lambda pairs, path: path.write_bytes(b"test sheet"))
    monkeypatch.setattr(regime.SceneReader, "single",
                        lambda self, image: dict(effect=.1, structure="pass", broken=0.))
    calls = []

    def picture(self, prompt, seed, **kwargs):
        gain = 0.
        if kwargs.get("raw"):
            assert kwargs["raw"] != raw["sha256"]
            gain = kwargs["gains"][0]
            assert kwargs["gains"] == [gain] * profile.steps
            calls.append((kwargs["raw"], gain, prompt))
        file = self.root / f"{prompt}-{gain}.png"
        file.write_text(str(gain))
        return file_pin(file)

    def measure(self, off, on, baseline):
        strength = float(Path(on["path"]).read_text())
        effect = .9 / (1. + abs(strength / unit - 1.))
        return dict(on=on, original=.1, boss=effect, candidate_structure="pass", baseline_structure="pass",
                    quality=1., matched=1., case=effect)

    def targets(runtime, parent, destination, *args, **kwargs):
        atomic_json(destination / "index.json", dict(identity=dict(layout=regime.SCENE_LAYOUT,
                                                                   field_recipe=dict(edit_scale=profile.cfg))))
        return cache

    def fit(out, targets, watched, rates, updates, *args, **kwargs):
        off = asdict(picture(out, "watched", 17))
        old = dict(case="watched", strength=unit, seed=17, off=off, on={"path": "stale"})
        result = dict(step=updates, raw=raw, pairs=[old])
        atomic_json(arm_path(out.root, rates) / "previews/4.json", result)
        return rates, result

    monkeypatch.setattr(regime.Outputs, "image", picture)
    monkeypatch.setattr(regime.SceneReader, "measure", measure)
    monkeypatch.setattr(regime, "add_boss_scenes", targets)
    monkeypatch.setattr(regime, "fit", fit)
    regime.run(tmp_path, "glass")
    result = read(tmp_path / "result.json")
    assert result["training_raw"] == raw and result["export_v2"]["status"] == "calibrated"
    assert result["strength_mode"] == ("searched" if searched else "fixed")
    assert {sha for sha, _, _ in calls} == {result["raw"]["sha256"]}
    assert result["alpha"] == pytest.approx(unit)
    if not searched:
        assert calls == [(result["raw"]["sha256"], unit, "watched")]
        assert result["samples"]["on"]["watched"]["path"] != "stale"
        return
    assert result["confirmation"]["status"] == "pass"
    assert {prompt for _, _, prompt in calls} >= {"search", "confirmation"}
    for key in ("collect", "fit", "add_boss_scenes", "calibrated_raw"):
        monkeypatch.setattr(regime, key, lambda *a, **kw: pytest.fail("Verify restarted training or calibration"))
    regime.run(tmp_path, "glass", verify_saved=True)
    assert read(tmp_path / "result.json") == result
