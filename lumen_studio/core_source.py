"""Admit the pinned training sources before construction or attachment."""
import hashlib
from importlib.metadata import distribution
import json
from pathlib import Path

LOCK = Path(__file__).with_name('engine-source.json')
COMMIT = '3139586d084cc118b0604f1a6b576197cfd33917'
PG_VERSION = '0.17.0'
PG_SOURCE_PROFILE = 'release-0.17.0'
PG_SOURCE_CLOSURE = 'e84664042fecffafa52ce64cf0bda312f3ddcb6acd4dd9728c24a9101e38520b'


def _source_files(dist, module, namespaces):
    root = Path(dist.locate_file('')).resolve()
    if Path(module.__file__).resolve() != root / module.__name__ / '__init__.py':
        raise ValueError('Training module is shadowed: ' + module.__name__)
    files = {}
    for namespace in namespaces:
        package = root / namespace
        if package.is_symlink() or not package.is_dir():
            raise ValueError('Anima source closure requires real package directories')
        for path in package.rglob('*'):
            if '__pycache__' in path.parts:
                continue
            if path.is_symlink():
                raise ValueError('Anima source closure rejects symlinks')
            if path.is_file():
                files[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return files


def _verify_hypergan(receipt):
    import hypergan
    from hypergan import backend

    runtime = distribution('hypergan')
    origin = json.loads(runtime.read_text('direct_url.json') or '{}')
    if (origin.get('url') != 'https://github.com/HyperGAN/HyperGAN.git'
            or origin.get('vcs_info', {}).get('commit_id') != receipt['hypergan_commit']
            or origin.get('subdirectory') is not None):
        raise ValueError('Anima requires the pinned HyperGAN training build')
    files = _source_files(runtime, hypergan, ['hypergan'])
    # The build stamp varies by wheel builder. Verify the Git revision above
    # and hash all the installed code and data independently of that stamp.
    files.pop('hypergan/_build_provenance.json', None)
    encoded = json.dumps(files, sort_keys=True, separators=(',', ':')).encode()
    if hashlib.sha256(encoded).hexdigest() != receipt['hypergan_sha256']:
        raise ValueError('Anima HyperGAN source closure differs')
    backend.verify_source(version=PG_VERSION, sha256=PG_SOURCE_CLOSURE)


def verify_comparison_core():
    """Admit the pinned engine for a new Cycle 28 comparison."""
    verify_core()
    return dict(core=COMMIT, particlegan=PG_VERSION)


def verify_joint_core():
    """Verify the joint2 winner (and the archived soft-min joint critic) and their engine."""
    core = verify_core()
    return dict(core=COMMIT, particlegan=PG_VERSION, closure_sha256=core)


def verify_core():
    """Check the product core and HyperGAN training build before opening a fit."""
    import particle_sliders
    from particle_sliders import engine
    receipt = json.loads(LOCK.read_text())
    if (receipt['schema'], receipt['source_commit'], receipt['version'],
            receipt['pg_version'], receipt['pg_source_profile']) != (
            'anima-engine-core-closure-v1', COMMIT, '0.17.0', PG_VERSION, PG_SOURCE_PROFILE):
        raise ValueError(f'Anima ParticleGAN {PG_VERSION} source receipt contradicts this cohort')
    core = distribution('particle-sliders-core')
    origin = json.loads(core.read_text('direct_url.json') or '{}')
    if (core.version != receipt['version']
            or (engine.PG_VERSION, engine.PG_SOURCE_PROFILE) != (PG_VERSION, PG_SOURCE_PROFILE)
            or receipt.get('namespaces') != ['concept_slider_core', 'particle_sliders']
            or (receipt.get('pg_source_commit'), receipt.get('pg_wheel_sha256')) != (
                engine.PG_SOURCE_COMMIT, engine.PG_WHEEL_SHA256)
            or origin.get('url') != 'https://github.com/HyperGAN/particle-sliders.git'
            or origin.get('vcs_info', {}).get('commit_id') != COMMIT
            or origin.get('subdirectory') != 'packages/particle-sliders-core'):
        raise ValueError(f'Anima requires core {COMMIT} and ParticleGAN {PG_VERSION}')
    if _source_files(core, particle_sliders, receipt['namespaces']) != receipt['source_sha256']:
        raise ValueError('Anima recursive core source/data closure differs')
    _verify_hypergan(receipt)
    return hashlib.sha256(LOCK.read_bytes()).hexdigest()
