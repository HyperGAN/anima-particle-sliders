"""Source installs retain cohort evidence and can rebuild the historical plugin."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile

from packaging.requirements import Requirement


ROOT = Path(__file__).resolve().parents[1]


def test_sdist_preserves_installers_locks_and_release_inputs(tmp_path):
    source = tmp_path / 'source'
    shutil.copytree(ROOT, source, ignore=shutil.ignore_patterns(
        '.git', '.venv*', 'build', 'dist', '*.egg-info', '__pycache__', '.pytest_cache'))
    archives = tmp_path / 'archives'
    code = 'from setuptools.build_meta import build_sdist; build_sdist({!r})'.format(str(archives))
    result = subprocess.run([sys.executable, '-I', '-c', code], cwd=source,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    archive, = archives.glob('*.tar.gz')
    extracted = tmp_path / 'extracted'
    with tarfile.open(archive) as file:
        file.extractall(extracted, filter='data')
    unpacked, = extracted.iterdir()
    # The installed source archive must contain both current build entry points.
    for name in ('requirements.txt', 'requirements-comfy.txt', 'requirements-legacy.txt',
                 'configs/anima/backend-constraints.txt', 'tests/test_phrase_cli.py',
                 'core.lock.json', 'core-legacy.lock.json', 'INSTALL-COHORTS.md',
                 'CORE081-CPU.md', 'PUBLICATION-STATUS.md', 'pytest.ini', '__init__.py',
                 'ACCELERATE-ADVISORY.md', 'CLEAN-INSTALL-CPU.md', 'MODERN-CORE-A794.md',
                 'release_tools/build.py', 'data/release-samples.json',
                 'cohorts/hypergan-hndl/build.py', 'cohorts/hypergan-hndl/pyproject.toml',
                 'cohorts/hypergan-hndl/anima_hndl/admission.py',
                 'cohorts/hypergan-hndl/anima_hndl/runtime.py',
                 'tests/hndl/test_anima_hndl.py', 'tests/hndl/test_loading_advisory.py',
                 'tests/hndl/test_input_admission.py',
                 'tests/lumen_studio/test_image_lifecycle081.py'):
        assert (unpacked / name).read_bytes() == (ROOT / name).read_bytes(), name
    sources = json.loads((unpacked / 'lumen_studio/engine-source.json').read_bytes())['anima_source_sha256']
    for name, expected in sources.items():
        assert hashlib.sha256((unpacked / name).read_bytes()).hexdigest() == expected, name
    requirements = (unpacked / 'requirements.txt').read_text().splitlines()
    assert [line for line in requirements if line and not line.startswith('#')] == ['.[native-field]']
    # Build a wheel from only the extracted sdist and exercise its release helper.
    wheels = tmp_path / 'wheels'
    output = tmp_path / 'plugin'
    output.mkdir()
    code = (
        'import sys\n'
        'from setuptools.build_meta import build_wheel\n'
        f'build_wheel({str(wheels)!r})\n'
        'sys.path.insert(0, ".")\n'
        'from pathlib import Path\n'
        'from release_tools.build import package_plugin\n'
        f'package_plugin(Path({str(output)!r}))\n'
    )
    result = subprocess.run([sys.executable, '-I', '-c', code], cwd=unpacked,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    wheel, = wheels.glob('*.whl')
    installed = tmp_path / 'installed'
    with zipfile.ZipFile(wheel) as file:
        assert 'lumen_studio/lifecycle.py' in file.namelist()
        assert 'configs/anima/requirements-cycle28.lock' in file.namelist()
        assert 'configs/anima/released-identity.json' in file.namelist()
        assert 'configs/anima/backend-constraints.txt' in file.namelist()
        phrase = 'anima_phrase_runtime/'
        scripts = {name.removeprefix(phrase) for name in file.namelist() if name.startswith(phrase)}
        project = tomllib.loads((unpacked / 'pyproject.toml').read_text())
        assert scripts == set(project['tool']['setuptools']['package-data']['anima_phrase_runtime'])
        assert {name for name in scripts if name.startswith('post-training/')} == {
            'post-training/campaign.py', 'post-training/guard.py', 'post-training/policy.json'}
        for name in scripts:
            assert hashlib.sha256(file.read(phrase + name)).hexdigest() == sources['research/' + name]
        for package in ('lumen_studio', 'lumen_studio_scoped'):
            for source_file in (ROOT / package).rglob('*.py'):
                assert file.read(str(source_file.relative_to(ROOT))) == source_file.read_bytes()
        assert not any(name.startswith('research/') for name in file.namelist())
        file.extractall(installed)
        assert 'lumen_studio/hndl_lifecycle.py' not in file.namelist()
        assert not any(name.startswith('anima_hndl/') for name in file.namelist())
    # Resolve the console entry through this wheel's own metadata away from the checkout.
    code = (
        'import sys, importlib.metadata as metadata\n'
        f'sys.path.insert(0, {str(installed)!r})\n'
        'dist = metadata.distribution("anima-particle-sliders")\n'
        'entry, = dist.entry_points.select(group="console_scripts", name="anima-vibe-phrase")\n'
        'entry.load()(["--help"])\n'
    )
    result = subprocess.run([sys.executable, '-I', '-c', code], cwd=tmp_path,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert '--review-teachers' in result.stdout and '--teachers-only' in result.stdout
    assert project['project']['version'] in result.stdout
    with zipfile.ZipFile(output / 'comfyui/anima-particle-sliders.zip') as file:
        expected = (ROOT / 'requirements-comfy.txt').read_bytes()
        assert file.read('anima-particle-sliders/requirements.txt') == expected
    # The independent build manifest must also work from only the sdist.
    candidate_wheels = tmp_path / 'candidate-wheels'
    result = subprocess.run([sys.executable, '-I', 'cohorts/hypergan-hndl/build.py',
                             '--out', str(candidate_wheels)], cwd=unpacked,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    candidate_wheel, = candidate_wheels.glob('*.whl')
    with zipfile.ZipFile(candidate_wheel) as file:
        metadata = file.read('anima_particle_sliders-0.4.0a1.dist-info/METADATA').decode()
        entrypoints = file.read('anima_particle_sliders-0.4.0a1.dist-info/entry_points.txt').decode()
        dependencies = [Requirement(line.removeprefix('Requires-Dist: '))
                        for line in metadata.splitlines() if line.startswith('Requires-Dist: ')]
        core, = [dep for dep in dependencies if dep.name == 'particle-sliders-core']
        assert core.extras == set()
        assert core.url == ('git+https://github.com/HyperGAN/particle-sliders.git@'
                            'b1f780decc516808cfd3019d5e5b674457161f86#subdirectory=packages/particle-sliders-core')
        assert 'anima-hndl = anima_hndl.lifecycle:BACKEND' in entrypoints
        assert '\nanima = ' not in entrypoints
        assert 'anima_hndl/cohort.json' in file.namelist()
        assert 'lumen_studio/hndl_lifecycle.py' not in file.namelist()
        closure = json.loads(file.read('anima_hndl/cohort.json'))
        for name, digest in closure['product_files'].items():
            assert hashlib.sha256(file.read(name)).hexdigest() == digest, name
        actual = {name for name in file.namelist()
                  if name.startswith(('lumen_studio/', 'anima_hndl/', 'configs/anima/'))
                  or name in ('particle_io.py', 'single_particle.py', 'comfy_particle.py')}
        assert actual - {'anima_hndl/cohort.json'} == set(closure['product_files'])
    # Building the new profile never retargets the default source manifest.
    assert (unpacked / 'pyproject.toml').read_bytes() == (ROOT / 'pyproject.toml').read_bytes()


def test_candidate_native_dependencies_preserve_the_current_model_cohort():
    default = tomllib.loads((ROOT / 'pyproject.toml').read_text())
    candidate = tomllib.loads((ROOT / 'cohorts/hypergan-hndl/pyproject.toml').read_text())
    assert candidate['project']['optional-dependencies']['native'] == default['project']['optional-dependencies']['native']
    core, = [dep for dep in default['project']['optional-dependencies']['native-field']
             if Requirement(dep).name == 'particle-sliders-core']
    candidate_core, = [dep for dep in candidate['project']['dependencies']
                       if Requirement(dep).name == 'particle-sliders-core']
    assert candidate_core != core
    assert core in (ROOT / 'requirements-comfy.txt').read_text().splitlines()
    assert default['project']['version'] == '0.6.0'
    assert candidate['project']['version'] == '0.4.0a1'
