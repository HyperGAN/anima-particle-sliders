"""Current installer identity; historical locks have separate environments."""
import ast
import hashlib
from importlib.metadata import distribution, version
import json
from pathlib import Path
import tomllib

from packaging.requirements import Requirement


ROOT = Path(__file__).resolve().parents[1]


def test_delivery_and_distillation_sources_are_in_the_release_receipt():
    receipt = json.loads((ROOT / "lumen_studio/engine-source.json").read_bytes())
    assert {"particle_sliders/export_v2.py", "particle_sliders/export_receipt.py",
            "particle_sliders/isolation.py", "particle_sliders/scalar_search.py"} <= set(receipt["source_sha256"])
    local = receipt["anima_source_sha256"]
    assert {"lumen_studio/export_v2.py", "lumen_studio/study/cli.py", "lumen_studio/study/replay.py",
            "lumen_studio/study/working_score.py", "release_tools/distill.py", "research/vibe-regime/regime.py",
            "research/vibe-regime/retained.py", "research/vibe-regime/slider_export.py",
            "research/vibe-regime/federated_inputs.py", "lumen_studio/phrase_cli.py",
            "lumen_studio/teacher_gallery.py", "lumen_studio/study/teachers.py",
            "lumen_studio/study/scene_prompts.py", "lumen_studio/study/teaching_profiles.py",
            "lumen_studio/study/directional_edits.py",
            "research/vibe-regime/teacher_checks.py", "research/vibe-regime/teacher_selection.py",
            "research/vibe-regime/paired_review.py", "research/post-training/guard.py"} <= set(local)
    for name, expected in local.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name


def test_current_installer_resolves_exact_public_core_and_hypergan():
    from hypergan import backend

    project = tomllib.loads((ROOT / 'pyproject.toml').read_text())['project']
    dependency, = [Requirement(value) for value in project['optional-dependencies']['native-field']
                   if Requirement(value).name == 'particle-sliders-core']
    commit = dependency.url.split('@')[-1].split('#')[0]
    lock = json.loads((ROOT / 'core.lock.json').read_text())
    receipt = json.loads((ROOT / 'lumen_studio/engine-source.json').read_text())
    assert lock['commit'] == receipt['source_commit'] == commit
    assert dependency.url in (ROOT / 'configs/anima/requirements.lock').read_text()
    vibe_lock = (ROOT / 'configs/anima/requirements-vibe.lock').read_text().splitlines()
    assert '-r requirements.lock' in vibe_lock
    assert project['optional-dependencies']['vibe'][0] in vibe_lock
    core = distribution('particle-sliders-core')
    origin = json.loads(core.read_text('direct_url.json'))
    assert origin['vcs_info']['commit_id'] == commit
    assert origin['subdirectory'] == 'packages/particle-sliders-core'
    assert core.version == '0.20.1'
    constraints = (ROOT / 'configs/anima/backend-constraints.txt').read_text().splitlines()
    assert [line for line in constraints if line.startswith('particlegan')] == [
        f"particlegan=={receipt['pg_version']}"
    ]
    assert receipt['pg_version'] == backend.version() == lock['version'] == core.version
    assert version('anima-particle-sliders') == project['version'] == '0.6.0'
    assert backend.version() == '0.20.1'
    from particle_sliders.engine import ConditionalParticleGAN, PG_VERSION, PG_SOURCE_PROFILE
    from lumen_studio.engine_training import ConditionalParticleGAN as product_engine
    assert product_engine is ConditionalParticleGAN
    assert (PG_VERSION, PG_SOURCE_PROFILE) == ('0.20.1', 'release-0.20.1')
    runtime = 'hypergan[train] @ git+https://github.com/HyperGAN/HyperGAN.git@' + receipt['hypergan_commit']
    assert runtime in project['dependencies']
    for extra in ('native-field', 'joint', 'cycle28'):
        # packaging versions differ in how they space the direct URL separator.
        actual = [Requirement(value) for value in project['optional-dependencies'][extra]]
        assert [req for req in actual if req.name in (dependency.name, 'hypergan')] == [dependency, Requirement(runtime)]
    for name in ('configs/anima/requirements.lock', 'configs/anima/requirements-joint.lock',
                 'configs/anima/requirements-cycle28.lock', 'requirements-comfy.txt'):
        pins = [Requirement(row) for row in (ROOT / name).read_text().splitlines()
                if row and not row.startswith('#')]
        assert [pin for pin in pins if pin.name == 'hypergan'] == [Requirement(runtime)]
        assert [pin for pin in pins if pin.name == dependency.name] == [dependency]
        assert all(pin.name != 'particlegan' for pin in pins)
    # Anima and the core must resolve to a single HyperGAN install, including
    # the core's components and joint2 extras, even though its version is unchanged.
    engine_pins = [Requirement(row) for row in core.requires if Requirement(row).name == 'hypergan']
    assert engine_pins and all(pin.url == Requirement(runtime).url for pin in engine_pins)
    hndl, = [Requirement(row) for row in (ROOT / 'configs/anima/requirements.lock').read_text().splitlines()
             if row.startswith('hndl==')]
    train_hndl, = [dep for dep in map(Requirement, distribution('hypergan').requires)
                   if dep.name == 'hndl' and dep.marker.evaluate({'extra': 'train'})]
    pinned_hndl, = hndl.specifier
    assert pinned_hndl.version in train_hndl.specifier
    foldlite, = [Requirement(row) for row in (ROOT / 'configs/anima/requirements.lock').read_text().splitlines()
                 if row.startswith('foldlitedb==')]
    hypergan_db, = [Requirement(row) for row in distribution('hypergan').requires
                    if Requirement(row).name == 'foldlitedb' and not Requirement(row).marker]
    pinned, = foldlite.specifier
    assert pinned.version in hypergan_db.specifier
    for group in [project['dependencies'], *project['optional-dependencies'].values()]:
        assert all(Requirement(value).name != 'particlegan' for value in group)


def test_anima_training_uses_hypergan_for_backend_operations():
    # Include the source-only native Vibe entry points the runner packages.
    for directory in ('lumen_studio', 'lumen_studio_scoped', 'research/vibe-regime'):
        for source in (ROOT / directory).rglob('*.py'):
            for node in ast.walk(ast.parse(source.read_text())):
                if isinstance(node, ast.Import):
                    assert all(item.name.split('.')[0] != 'particlegan' for item in node.names), source
                if isinstance(node, ast.ImportFrom):
                    assert (node.module or '').split('.')[0] != 'particlegan', source
                if isinstance(node, ast.Call) and node.args:
                    name = getattr(node.func, 'attr', None) or getattr(node.func, 'id', None)
                    if name in ('version', 'distribution', 'import_module', '__import__'):
                        assert getattr(node.args[0], 'value', None) != 'particlegan', source


def test_current_recursive_source_guard_and_old_profile_refusal():
    import pytest
    from lumen_studio.core_source import COMMIT, verify_comparison_core, verify_core, verify_joint_core
    closure = verify_core()
    assert len(closure) == 64
    assert verify_joint_core() == dict(core=COMMIT, particlegan='0.20.1', closure_sha256=closure)
    assert verify_comparison_core() == dict(core=COMMIT, particlegan='0.20.1')
    from particle_sliders.engine import validate_engine_domain
    # Core main (post-317e0c1c) treats the PG source profile as recorded
    # provenance, not an admission gate; anima's own receipt closure
    # above remains the cohort gate. The engine still refuses an
    # undeclared penalty input domain.
    with pytest.raises(ValueError, match='penalty_input_domain'):
        validate_engine_domain((1, 4, 1, 2, 2), response_domain='continuous_field',
                               pg_source_profile='release-99.0.0',
                               penalty_input_domain='release-99.0.0')



def test_current_receipt_tampering_refuses_before_runtime(tmp_path, monkeypatch):
    import pytest
    from lumen_studio import core_source, lifecycle
    receipt = json.loads(core_source.LOCK.read_text())
    receipt['pg_version'] = '99.0.0'
    path = tmp_path / 'wrong-source.json'
    path.write_text(json.dumps(receipt))
    monkeypatch.setattr(core_source, 'LOCK', path)
    with pytest.raises(ValueError, match='contradicts'):
        lifecycle.validate_runtime({})


def test_runtime_and_backend_tampering_refused_before_training(monkeypatch):
    import pytest
    from lumen_studio import core_source

    receipt = json.loads(core_source.LOCK.read_text())
    with pytest.raises(ValueError, match='pinned HyperGAN'):
        core_source._verify_hypergan(dict(receipt, hypergan_commit='0' * 40))
    with pytest.raises(ValueError, match='HyperGAN source closure'):
        core_source._verify_hypergan(dict(receipt, hypergan_sha256='0' * 64))
    monkeypatch.setattr(core_source, 'PG_SOURCE_CLOSURE', '0' * 64)
    with pytest.raises(ValueError, match='source closure'):
        core_source.verify_joint_core()


def test_training_constraint_matches_verified_backend_and_ci():
    from lumen_studio.core_source import PG_VERSION

    constraint = 'configs/anima/backend-constraints.txt'
    rows = (ROOT / constraint).read_text().splitlines()
    pins = [Requirement(row) for row in rows if row and not row.startswith('#')]
    assert pins == [Requirement(f'particlegan=={PG_VERSION}')]
    assert f'-c {constraint}' in (ROOT / '.github/workflows/ci.yml').read_text()
    assert f'-c {constraint}' in (ROOT / 'INSTALL-COHORTS.md').read_text()
