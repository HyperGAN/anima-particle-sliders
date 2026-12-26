"""The shipped Comfy archive imports without a checkout on Python's path."""
from pathlib import Path
import subprocess
import sys
import zipfile

import particle_sliders

from release_tools.build import package_plugin


def test_comfy_archive_contains_validation_and_imports_in_isolated_python(tmp_path):
    package_plugin(tmp_path)
    archive = tmp_path / 'comfyui/anima-particle-sliders.zip'
    with zipfile.ZipFile(archive) as file:
        assert 'anima-particle-sliders/lumen_studio/checkpoint_validation.py' in file.namelist()
        root = Path(__file__).resolve().parents[1]
        requirements = (root / 'requirements-comfy.txt').read_bytes()
        assert file.read('anima-particle-sliders/requirements.txt') == requirements
        assert file.read('anima-particle-sliders/INSTALL-COHORTS.md') == (root / 'INSTALL-COHORTS.md').read_bytes()
        file.extractall(tmp_path / 'extract')
    plugin = tmp_path / 'extract/anima-particle-sliders'
    shared_src = Path(particle_sliders.__file__).resolve().parents[1]
    code = (
        'import sys\nfrom pathlib import Path\n'
        f'sys.path[:0] = [{str(plugin)!r}, {str(shared_src)!r}]\n'
        'import comfy_particle, single_particle\n'
        'import lumen_studio.checkpoint_validation as validation\n'
        'import json\n'
        'from lumen_studio.particle_merge import rack_identity_accepted\n'
        f'root = Path({str(plugin)!r}).resolve()\n'
        'for module in (comfy_particle, single_particle, validation):\n'
        '    assert Path(module.__file__).resolve().is_relative_to(root), module.__file__\n'
        'configs = root / "configs/anima"\n'
        'prior = json.loads((configs / "rack-inference-joint2.json").read_text())["profiles"][0]\n'
        'replay = json.loads((configs / "hypergan-replay.json").read_text())\n'
        'model = replay["models"][prior["current"]["model"]]\n'
        'current = dict(prior["current"], environment_sha256=replay["current_environment"],\n'
        '               runtime_sha256=model["current_runtime"])\n'
        'assert rack_identity_accepted(dict(model_identity=prior["source"], format=prior["format"]), current)\n'
        'import torch\nassert not torch.cuda.is_initialized()\n'
    )
    result = subprocess.run([sys.executable, '-I', '-c', code], cwd=tmp_path,
        capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
