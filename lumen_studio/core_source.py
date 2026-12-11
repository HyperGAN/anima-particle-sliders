"""Admit the pinned training sources before construction or attachment."""
import hashlib
from importlib.metadata import distribution, version
import json
from pathlib import Path

LOCK = Path(__file__).with_name('engine-source.json')
COMMIT = 'd19d573645001a4bdffebe933d79911319965d21'
PG_VERSION = '0.17.0'
PG_SOURCE_PROFILE = 'release-0.17.0'
PG_SOURCE_CLOSURE = 'e84664042fecffafa52ce64cf0bda312f3ddcb6acd4dd9728c24a9101e38520b'


def _verify_namespace(dist, module, namespaces, expected):
    root = Path(dist.locate_file('')).resolve()
    if Path(module.__file__).resolve() != root / namespaces[0] / '__init__.py':
        raise ValueError('Training module is shadowed: ' + module.__name__)
    files = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for ns in namespaces for p in (root / ns).rglob('*')
             if p.is_file() and '__pycache__' not in p.parts}
    encoded = json.dumps(files, sort_keys=True, separators=(',', ':')).encode()
    if hashlib.sha256(encoded).hexdigest() != expected:
        raise ValueError('Training source closure differs for ' + module.__name__)


def verify_comparison_core():
    """Admit the pinned engine for a new Cycle 28 comparison."""
    verify_core()
    return dict(core=COMMIT, particlegan=PG_VERSION)


def verify_joint_core():
    """Verify the joint2 winner (and the archived soft-min joint critic) and their engine."""
    core = verify_core()
    return dict(core=COMMIT, particlegan=PG_VERSION, closure_sha256=core)


def verify_core():
    """Check both published distributions and return the bound core receipt hash."""
    import particlegan
    import particle_sliders
    from particle_sliders import engine
    receipt = json.loads(LOCK.read_text())
    if (receipt['schema'], receipt['source_commit'], receipt['version'],
            receipt['pg_version'], receipt['pg_source_profile']) != (
            'anima-engine-core-closure-v1', COMMIT, '0.17.0', PG_VERSION, PG_SOURCE_PROFILE):
        raise ValueError(f'Anima ParticleGAN {PG_VERSION} source receipt contradicts this cohort')
    core = distribution('particle-sliders-core')
    origin = json.loads(core.read_text('direct_url.json') or '{}')
    if (core.version != receipt['version'] or version('particlegan') != PG_VERSION
            or (engine.PG_VERSION, engine.PG_SOURCE_PROFILE) != (PG_VERSION, PG_SOURCE_PROFILE)
            or receipt.get('namespaces') != ['concept_slider_core', 'particle_sliders']
            or (receipt.get('pg_source_commit'), receipt.get('pg_wheel_sha256')) != (
                engine.PG_SOURCE_COMMIT, engine.PG_WHEEL_SHA256)
            or origin.get('url') != 'https://github.com/HyperGAN/particle-sliders.git'
            or origin.get('vcs_info', {}).get('commit_id') != COMMIT
            or origin.get('subdirectory') != 'packages/particle-sliders-core'):
        raise ValueError(f'Anima requires core {COMMIT} and ParticleGAN {PG_VERSION}')
    root = Path(core.locate_file('')).resolve()
    if Path(particle_sliders.__file__).resolve() != root / 'particle_sliders/__init__.py':
        raise ValueError('Anima shared-core import is shadowed')
    actual = {}
    for namespace in receipt['namespaces']:
        package = root / namespace
        if package.is_symlink() or not package.is_dir():
            raise ValueError('Anima core source closure requires real package directories')
        for path in package.rglob('*'):
            if '__pycache__' in path.parts:
                continue
            if path.is_symlink():
                raise ValueError('Anima core source closure rejects symlinks')
            if path.is_file():
                actual[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != receipt['source_sha256']:
        raise ValueError('Anima recursive core source/data closure differs')
    _verify_namespace(distribution('particlegan'), particlegan, ('particlegan',), PG_SOURCE_CLOSURE)
    return hashlib.sha256(LOCK.read_bytes()).hexdigest()
