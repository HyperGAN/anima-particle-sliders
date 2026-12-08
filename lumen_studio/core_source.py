"""Admit the new ParticleGAN 0.16.0 cohort before runtime construction or attachment."""
import hashlib
from importlib.metadata import distribution, version
import json
from pathlib import Path

LOCK = Path(__file__).with_name('engine-source.json')
COMMIT = '10d5441b278a93acc0902c8faeecc4c7d2e72b22'
PG_0162_CLOSURE = 'b286c2987eb0312ac3c6ae4ec7718543a77544269449c4beaf5b24e9cdd0e7b5'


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
    """Admit the same public sources used by cycle28, including the pin-removed core."""
    import particle_sliders
    import particlegan
    core = distribution('particle-sliders-core')
    pg = distribution('particlegan')
    origin = json.loads(core.read_text('direct_url.json') or '{}')
    commit = '53bb63a263b1b568dcb318c621a8693f8852ce19'
    if (core.version != '0.16.0' or pg.version != '0.16.2'
            or origin.get('vcs_info', {}).get('commit_id') != commit):
        raise ValueError('Anima comparison requires ParticleGAN 0.16.2 and core ' + commit)
    _verify_namespace(core, particle_sliders, ('particle_sliders', 'concept_slider_core'),
                      'b05d97cedf71c4bb92f7d1d6373cbfcd2bb88aec926c72965a980cafb9584b9e')
    _verify_namespace(pg, particlegan, ('particlegan',), PG_0162_CLOSURE)
    return dict(core=commit, particlegan='0.16.2')


def verify_joint_core():
    """Verify the corrected critic and the engine used by the paired campaign."""
    import particlegan

    core = _verify_core('release-0.16.2', '0.16.2')
    _verify_namespace(distribution('particlegan'), particlegan, ('particlegan',), PG_0162_CLOSURE)
    return dict(core=COMMIT, particlegan='0.16.2', closure_sha256=core)


def verify_core():
    return _verify_core('release-0.16.0', '0.16.0')


def _verify_core(profile, installed_pg):
    import particle_sliders
    from particle_sliders.engine import PG_VERSION, PG_SOURCE_PROFILE, PG_SOURCE_COMMIT, PG_WHEEL_SHA256
    from particle_sliders.engine import _released_sources
    receipt = json.loads(LOCK.read_text())
    if (receipt['schema'], receipt['source_commit'], receipt['version'],
            receipt['pg_version'], receipt['pg_source_profile']) != (
            'anima-engine-core-closure-v1', COMMIT, '0.16.0', '0.16.0', 'release-0.16.0'):
        raise ValueError('Anima ParticleGAN 0.16.0 source receipt contradicts this cohort')
    core = distribution('particle-sliders-core')
    origin = json.loads(core.read_text('direct_url.json') or '{}')
    if (core.version != receipt['version'] or version('particlegan') != installed_pg
            or (PG_VERSION, PG_SOURCE_PROFILE) != ('0.16.0', 'release-0.16.0')
            or receipt.get('namespaces') != ['concept_slider_core', 'particle_sliders']
            or (receipt.get('pg_source_commit'), receipt.get('pg_wheel_sha256')) != (PG_SOURCE_COMMIT, PG_WHEEL_SHA256)
            or origin.get('url') != 'https://github.com/HyperGAN/particle-sliders.git'
            or origin.get('vcs_info', {}).get('commit_id') != COMMIT
            or origin.get('subdirectory') != 'packages/particle-sliders-core'):
        raise ValueError(f'Anima requires core {COMMIT} and ParticleGAN {installed_pg}')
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
    _released_sources(profile=profile)
    return hashlib.sha256(LOCK.read_bytes()).hexdigest()
