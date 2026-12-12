"""Explicit fresh/resume/fork integration; no loader, runner or optimizer math here."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import torch
from safetensors.torch import load_file

from particle_sliders.lifecycle import native_cleanup
from lumen_studio.response_binding import AnimaRuntimeResponseAdapter
from particle_sliders.engine import ConditionalParticleGAN
from lumen_studio.comparison import ARCHITECTURES, V2, ComparisonCritic, PairedFormCritic
from lumen_studio.core_source import verify_core, verify_comparison_core, verify_joint_core
from lumen_studio.joint_critic import (
    JOINT, JOINT2, NativeJointCritic, joint2_geometry, joint_geometry, native_joint2_critic,
)
from lumen_studio.learning_rates import recipe_learning_rates
from lumen_studio.particles import ParticleAdapter
from lumen_studio.engine_training import EngineTrainer, CachedResponses, NativeFieldCritic
from . import PROFILE
from . import policy

FULL_SCHEMA = 'anima-explicit-scoped-v2-FULL'
RAW_SCHEMA = 'anima-explicit-scoped-v2-native-RAW-sidecar'
FORK_SCHEMA = 'anima-explicit-scoped-v2-RAW-fork-v1'


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def source_record(path):
    path = Path(path).absolute()
    raw = path.read_bytes()
    return dict(file=path.name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def source_identity(architecture=None, generator_profile=None):
    # verify_core() independently checks the complete installed core.
    from lumen_studio import particles, engine_training, response_binding
    from particle_sliders import backends, engine, lifecycle
    sources = {name: source_record(module.__file__) for name, module in (
        ('fresh_training', __import__(__name__, fromlist=['__file__'])),
        ('fresh_policy', policy), ('particles', particles), ('engine_training', engine_training),
        ('backends', backends), ('engine', engine), ('lifecycle', lifecycle),
        ('response_binding', response_binding))}
    if architecture is not None:
        from lumen_studio import comparison
        sources["comparison"] = source_record(comparison.__file__)
        if architecture in (JOINT, JOINT2):
            from lumen_studio import joint_critic
            sources["joint_core"] = verify_joint_core()
            sources["joint_critic"] = source_record(joint_critic.__file__)
        else:
            sources["comparison_core"] = verify_comparison_core()
    if generator_profile is not None:
        from lumen_studio import response_noise, edit_coordinate_critic
        sources["response_noise"] = source_record(response_noise.__file__)
        sources["edit_coordinate_critic"] = source_record(edit_coordinate_critic.__file__)
    return sources


@dataclass(frozen=True)
class Checkpoint:
    """Whole-file pin returned by save(), required for an explicit resume."""
    path: str
    bytes: int
    sha256: str


def file_pin(path):
    path = Path(path).absolute()
    with path.open('rb') as stream:
        size = os.fstat(stream.fileno()).st_size
        sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    return Checkpoint(str(path), size, sha)


def _read_full(pin):
    if (not isinstance(pin, Checkpoint) or type(pin.bytes) is not int or pin.bytes < 1
            or not isinstance(pin.sha256, str) or len(pin.sha256) != 64
            or any(c not in '0123456789abcdef' for c in pin.sha256)):
        raise ValueError('explicit typed whole-file FULL pin required; no legacy migration')
    path = Path(pin.path).absolute()
    with path.open('rb') as stream:
        before = os.fstat(stream.fileno())
        if before.st_size != pin.bytes or hashlib.file_digest(stream, 'sha256').hexdigest() != pin.sha256:
            raise ValueError('FULL whole-file pin differs')
        stream.seek(0)
        packet = torch.load(stream, map_location='cpu', weights_only=True)
        after = os.fstat(stream.fileno())
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError('FULL changed during read')
    keys = {'schema', 'profile', 'cohort_id', 'options', 'sources', 'initialization', 'game', 'ema_decay'}
    if (not isinstance(packet, dict) or set(packet) != keys or packet['schema'] != FULL_SCHEMA
            or packet['profile'] != PROFILE or packet['ema_decay'] is not None
            or not isinstance(packet['game'], dict)):
        raise ValueError('only this new profile FULL is supported; old cohorts retain original entrypoints')
    return packet


def valid_receipt(receipt, *, cohort_id, seed, sources):
    """A cohort begins once: scoped fresh initialization or a pinned parent RAW."""
    if (not isinstance(receipt, dict) or receipt.get('policy') != policy.POLICIES['anima']
            or receipt.get('cohort_id') != cohort_id or receipt.get('seed') != seed
            or receipt.get('source_identity') != sources or receipt.get('completed_steps') != 0
            or receipt.get('selection') != 'raw' or receipt.get('ema_decay') is not None):
        return False
    if receipt.get('schema') == policy.SCHEMA:
        return receipt.get('restored_from') is None
    parent = receipt.get('parent')
    return (receipt.get('schema') == FORK_SCHEMA and isinstance(parent, dict)
            and isinstance(parent.get('raw'), dict)
            and receipt.get('restored_from') == parent['raw'].get('sha256')
            and type(receipt.get('inherited_steps')) is int and receipt['inherited_steps'] >= 1)


def state_sha(state):
    """One digest for an ordered tensor state; names, types and shapes are bound."""
    rows = [[name, str(value.dtype), list(value.shape), policy.tensor_sha(value)]
            for name, value in state.items()]
    return hashlib.sha256(canonical(rows).encode()).hexdigest()


def _read_parent(pin, runtime_identity):
    """Validate a trained RAW and both sidecars before any component is built."""
    if not isinstance(pin, Checkpoint) or file_pin(pin.path) != pin:
        raise ValueError('fork requires an exact whole-file pin of the parent RAW')
    path = Path(pin.path).absolute()
    records = {}
    for suffix in ('.scoped.json', '.engine.json'):
        raw = path.with_suffix(suffix).read_bytes()
        records[suffix] = json.loads(raw), hashlib.sha256(raw).hexdigest()
    (sidecar, sidecar_sha), (engine, engine_sha) = records['.scoped.json'], records['.engine.json']
    steps = sidecar.get('completed_steps')
    receipt = sidecar.get('initialization')
    if (sidecar.get('schema') != RAW_SCHEMA or sidecar.get('profile') != PROFILE
            or sidecar.get('native_RAW_sha256') != pin.sha256
            or sidecar.get('selection') != 'raw' or sidecar.get('ema_decay') is not None
            or sidecar.get('model_identity') != runtime_identity
            or type(steps) is not int or steps < 1 or not isinstance(sidecar.get('options'), dict)
            or not valid_receipt(receipt, cohort_id=sidecar.get('cohort_id'),
                                 seed=sidecar['options'].get('seed'), sources=sidecar.get('sources'))):
        raise ValueError('parent RAW sidecar is not a trained raw-weight export for this model')
    if (engine.get('schema') != 'anima-engine-export-v1' or engine.get('sha256') != pin.sha256
            or engine.get('weights') != 'live' or engine.get('completed_steps') != steps):
        raise ValueError('parent RAW native export record differs from its sidecar')
    return dict(
        raw=dict(file=path.name, bytes=pin.bytes, sha256=pin.sha256),
        scoped_sidecar_sha256=sidecar_sha, engine_sidecar_sha256=engine_sha,
        cohort_id=sidecar['cohort_id'], completed_steps=steps,
        inherited_steps=receipt.get('inherited_steps', 0) + steps,
        options=deepcopy(sidecar['options']), sources=deepcopy(sidecar['sources']),
        initialization_sha256=hashlib.sha256(canonical(receipt).encode()).hexdigest(),
        cache_fingerprint=sidecar['cache_identity']['index']['fingerprint'])


def equal_state(left, right):
    """Typed tensor/container equality; never serialize state through JSON."""
    if isinstance(left, torch.Tensor):
        return (isinstance(right, torch.Tensor) and left.dtype == right.dtype
                and left.shape == right.shape and torch.equal(left.detach().cpu(), right.detach().cpu()))
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal_state(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(equal_state(a, b) for a, b in zip(left, right))
    return left == right


def _write_new(path, writer):
    """Durable atomic exclusive publication: never overwrite an old checkpoint."""
    path = Path(path)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        os.unlink(temporary)
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_json(path, value):
    raw = (canonical(value) + '\n').encode()
    _write_new(path, lambda stream: stream.write(raw))


class ReceiptBackend:
    """Delegate every native method to the exact original core adapter object."""
    def __init__(self, backend, initialization, sources):
        self.backend = backend  # Original class remains in core's Source traversal.
        self.network, self.particles = backend.network, backend.particles
        self._initialization, self._sources = deepcopy(initialization), deepcopy(sources)

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def metadata(self):
        return dict(self.backend.metadata(), fresh_initialization=dict(
            profile=PROFILE, receipt=deepcopy(self._initialization), sources=deepcopy(self._sources)))


class ImageFieldRows:
    """Expose one-frame Anima velocity fields as NCHW at the ParticleGAN boundary."""
    def __init__(self, native, *, paired=False):
        self.paired = paired
        self.native = native
        batch, channels, frames, height, width = native.response_shape
        if frames != 1:
            raise ValueError("Anima image comparison requires a single frame")
        self.response_shape = (batch, channels, height, width)

    def __len__(self):
        return len(self.native)

    def __getitem__(self, index):
        prepared = self.native[index]
        return replace(prepared, target=prepared.target.squeeze(2), neutral=prepared.neutral.squeeze(2))

    def conditions(self, indices):
        if self.paired:
            rows = [self.native[i] for i in indices.tolist()]
            return torch.cat([torch.cat((r.target.flatten(1), r.neutral.flatten(1)), dim=1) for r in rows])
        return self.native.conditions(indices)

    def identity(self):
        return self.native.identity()


class ImageFieldBackend(ReceiptBackend):
    def generated(self, prepared):
        # The denoiser and its shape validation still receive a native 5D row.
        native = replace(prepared, target=prepared.target.unsqueeze(2), neutral=prepared.neutral.unsqueeze(2))
        return self.backend.generated(native).squeeze(2)


class Attachment:
    """Borrow an admitted runtime; restore callbacks and only our attachment."""
    def __init__(self, runtime, variation):
        self.runtime, self.variation = runtime, variation
        self.adapter = None
        self.closed = False
        self.closing = False
        self.cleanup_pending = False
        self._native_restore_pending = True
        if not isinstance(variation, str) or not variation.strip() or variation in runtime.mixer.adapters:
            raise ValueError('explicit unused adapter name required')
        self.original_handles = set(runtime.mixer.handles)
        # Binding the original backend changes native checkpoint callbacks.
        self.restore_native = native_cleanup(runtime.transformer)

    def attach(self, adapter):
        self.adapter = adapter
        self.runtime.mixer.add(self.variation, adapter)
        return AnimaRuntimeResponseAdapter(self.runtime, adapter, self.variation)

    def close(self):
        if self.closed:
            return
        # Closing immediately prevents further training/inference, but a failed
        # cleanup remains retryable. Never discard the handle/callback owners.
        self.closing = True
        errors = []
        try:
            mixer = self.runtime.mixer
            if self.adapter is not None and mixer.adapters.get(self.variation) is self.adapter:
                mixer.adapters.pop(self.variation)
                mixer.strengths.pop(self.variation, None)
            if not mixer.adapters:
                for handle in tuple(mixer.handles):
                    if handle not in self.original_handles:
                        try:
                            handle.remove()
                            mixer.handles.remove(handle)  # Only after successful removal.
                        except BaseException as error:
                            errors.append(error)
        except BaseException as error:
            errors.append(error)
        if self._native_restore_pending:
            try:
                self.restore_native()
                self._native_restore_pending = False
            except BaseException as error:
                errors.append(error)
        self.cleanup_pending = bool(errors)
        if errors:
            raise BaseExceptionGroup('owned Anima cleanup failures; retry close()', errors)
        self.closed, self.closing = True, False


class FreshTrainer(EngineTrainer):
    """Versioned explicit new cohort; inherited update keeps original PG formula.

    No call to EngineTrainer.__init__: that historical entry auto-restores a bare
    packet after constructing a game. Here intent and FULL metadata are resolved
    before any added adapter/critic, and initialization precedes optimizers.

    mode="fork" starts a separate cohort from a trained parent RAW. The adapter
    branches, routing and particle bank are loaded strictly before the optimizers
    exist. The critic, optimizer slots and sampling streams are the seeded fresh
    ones, so two children with the same seed differ only in their targets. The
    child counts its own updates from zero and records the inherited count.
    With ``critic_from``, the fork also carries the trained critic weights of the
    parent's own FULL. Optimizer slots and sampling streams are still fresh.
    """
    def __init__(self, runtime, cache, directory, variation, *, mode, cohort_id,
                 resume=None, fork=None, critic_from=None, seed=7, batch_size=2, total_steps=100,
                 response_scale=1., sigma=1., critic_width=32,
                 native_admission=None, lr=None, d_lr_mult=None,
                 prior_lr_mult=None, numerical_profile=None, ema_decay=None, preset='unified_v20', architecture=None,
                 paired_spectral_norm=None, pair_width=128, pair_coordinates="absolute", generator_profile=None):
        # All intent/packet/config checks precede the first component constructor.
        if mode not in ('fresh', 'resume', 'fork') or not isinstance(cohort_id, str) or not cohort_id.strip():
            raise ValueError('explicit fresh|resume|fork mode and new-profile cohort_id required')
        if (resume is None) != (mode != 'resume') or (fork is None) != (mode != 'fork'):
            raise ValueError('fresh refuses saved state; resume requires an exact new-profile FULL; '
                             'fork requires an exact parent RAW')
        if ema_decay is not None:
            raise ValueError('weight EMA is disabled; RAW only')
        if (type(seed) is not int or not 0 <= seed < 2**63 - 100
                or type(batch_size) is not int or not 2 <= batch_size <= 512
                or type(total_steps) is not int or total_steps < 1
                or type(critic_width) is not int or not 1 <= critic_width <= 512
                or any(isinstance(x, bool) or not isinstance(x, (int, float))
                       or not math.isfinite(x) or x <= 0 for x in (response_scale, sigma))):
            raise ValueError('invalid explicit new-profile construction options')
        if preset not in ('unified_v20', "empf", "bispf_optimized"):
            raise ValueError("unsupported Anima training preset")
        self.directory = Path(directory).absolute()
        if self.directory.exists():
            raise FileExistsError('new output directory required; no implicit restore/overwrite')
        if runtime.device.type != 'cpu' and not callable(native_admission):
            raise ValueError('native runtime requires owner admission before component construction')
        learning_rates = recipe_learning_rates(lr=lr, d_lr_mult=d_lr_mult, prior_lr_mult=prior_lr_mult)
        self.options = dict(seed=seed, batch_size=batch_size, total_steps=total_steps,
            response_scale=response_scale, sigma=sigma, critic_width=critic_width,
            learning_rates=learning_rates, numerical_profile=numerical_profile, ema_decay=None,
            variation=variation, preset=preset)
        joint = architecture == JOINT
        # Fresh default: the joint2 winner (shared-net r16 generator, joint2 critic,
        # Joint2Game). ``joint`` is the archived soft-min cohort.
        joint2 = architecture == JOINT2
        self.sources = source_identity(architecture, generator_profile)
        if paired_spectral_norm is not None and (architecture != V2 or type(paired_spectral_norm) is not bool):
            raise ValueError("Paired-form critic requires the v2 generator and a boolean normalization choice")
        if (type(pair_width) is not int or not 1 <= pair_width <= 512 or pair_coordinates not in ("absolute", "edit")
                or (paired_spectral_norm is None and (pair_width != 128 or pair_coordinates != "absolute"))):
            raise ValueError("Invalid paired critic settings")
        if generator_profile is not None:
            from lumen_studio import response_noise
            if (generator_profile not in (response_noise.PROFILE, response_noise.SCALAR_PROFILE)
                    or architecture != V2 or paired_spectral_norm is not True):
                raise ValueError("Spatial transfer requires the paired Anima v2 recipe")
            if response_scale != 1.:
                raise ValueError("Native response-noise transfer requires unscaled engine samples")
            sigma = response_noise.training_edit_rms(cache)
            self.options.update(generator_profile=generator_profile, sigma=sigma)
        if architecture is None:
            verify_core()
        else:
            if (not (joint or joint2) and architecture not in ARCHITECTURES) or preset != "unified_v20" or fork is not None:
                raise ValueError("Image architecture requires fresh or resumed unified_v20")
            if joint2:
                from particle_sliders.joint2 import PRESET as JOINT2_PRESET, RESPONSE_SCALE, SIGMA
                if (preset, sigma, response_scale) != (JOINT2_PRESET, SIGMA, RESPONSE_SCALE):
                    raise ValueError("particle-joint2-r16-v1 requires unified_v20, sigma 0.15 and response scale 1")
                if paired_spectral_norm is not None or generator_profile is not None:
                    raise ValueError("The joint2 winner carries its own generator and critic")
                geometry = joint2_geometry()
                self.options.update(architecture=architecture, geometry=geometry,
                                    critic_width=geometry["critic_width"], response_layout="single-frame-NCHW")
            else:
                spec = ARCHITECTURES[V2 if joint else architecture]
                self.options.update(architecture=architecture, critic_width=spec.critic_width, geometry=asdict(spec),
                                    response_layout="single-frame-NCHW")
            if joint:
                geometry = dict(rank=spec.rank, particles=spec.particles, branch_width=spec.branch_width,
                                **joint_geometry())
                self.options.update(geometry=geometry, critic_width=geometry["critic_width"])
            elif paired_spectral_norm is not None:
                geometry = dict(rank=spec.rank, particles=spec.particles, branch_width=spec.branch_width,
                                critic_width=pair_width, per_position=True, hidden_layers=2,
                                critic="paired-form-mlp", condition="target-neutral", spectral_norm=paired_spectral_norm)
                if pair_coordinates != "absolute":
                    geometry["pair_coordinates"] = pair_coordinates
                if generator_profile:
                    channels = cache[0]["positive"].shape[1]
                    geometry.update(generator="shared-caption-displacement", spatial_mask="independent-sigmoid-4x4",
                        critic="per-site-quadratic", coordinate_mode="edit-quadratic", hidden_layers=0,
                        critic_width=channels, training_edit_rms=sigma, feature_scale=math.hypot(sigma,sigma),
                        response_scale=1., sigma_rule="training-edit-rms")
                    if generator_profile == response_noise.SCALAR_PROFILE:
                        geometry.update(spatial_mask=False, field_gain="one-learned-scalar")
                self.options.update(geometry=geometry, critic_width=geometry["critic_width"])
        packet = _read_full(resume) if mode == 'resume' else None
        if packet is not None:
            if (packet['cohort_id'] != cohort_id or packet['options'] != self.options
                    or packet['sources'] != self.sources):
                raise ValueError('FULL options/cohort/Source profile differs')
            receipt = packet['initialization']
            if not valid_receipt(receipt, cohort_id=cohort_id, seed=seed, sources=self.sources):
                raise ValueError('FULL lacks its original new-profile initialization receipt')
        parent = _read_parent(fork, runtime.identity) if mode == 'fork' else None
        if parent is not None and parent['cohort_id'] == cohort_id:
            raise ValueError('a fork is a new cohort; resume the parent FULL to continue its own')
        trained_critic = None
        if critic_from is not None:
            if parent is None:
                raise ValueError('a trained critic is carried only into a fork of its own RAW')
            donor = _read_full(critic_from)
            if (donor['cohort_id'] != parent['cohort_id'] or donor['options'] != parent['options']
                    or donor['game'].get('completed_steps') != parent['completed_steps']):
                raise ValueError('critic FULL is not the saved state of the parent RAW')
            trained_critic = donor['game']['critic']
        self.runtime, self.variation, self.cohort_id = runtime, variation, cohort_id
        self.responses = CachedResponses(cache, runtime, variation, numerical_profile=numerical_profile)
        self._frozen_identity = self.responses.identity()
        self._native_admission, self._native_admitted = native_admission, False
        self._attachment = Attachment(runtime, variation)
        try:
            devices = [runtime.device.index or 0] if runtime.device.type == 'cuda' else []
            # Original bank→branches→critic constructor order and host laws stay.
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(seed)
                self.adapter = ParticleAdapter(runtime.transformer, winner=joint or architecture == V2,
                                               generator_profile=generator_profile, joint2=joint2).to(runtime.device)
                if joint2:
                    critic = native_joint2_critic(self.responses.response_shape[1])
                elif joint:
                    critic = NativeJointCritic(self.responses.response_shape[1], response_scale)
                elif generator_profile:
                    from lumen_studio.edit_coordinate_critic import EditCoordinateCritic
                    critic = EditCoordinateCritic(self.responses.response_shape[1], response_scale,
                        mode="edit-quadratic", edit_rms=sigma, sigma=sigma)
                elif paired_spectral_norm is not None:
                    critic = PairedFormCritic(self.responses.response_shape[1], response_scale,
                                              spectral_norm=paired_spectral_norm, width=pair_width,
                                              coordinates=pair_coordinates)
                elif architecture:
                    critic = ComparisonCritic(architecture, self.responses.response_shape)
                else:
                    critic = NativeFieldCritic(self.responses.response_shape[1], self.responses.embedding_width + 4, critic_width)
                critic = critic.to(runtime.device)
            if mode == 'fresh':
                receipt = policy.initialize('anima', self.adapter, critic,
                    construction=policy.Construction('fresh', cohort_id,
                        hashlib.sha256(policy.canonical(self.options).encode()).hexdigest()),
                    options=self.options, seed=seed, source_identity=self.sources,
                    particles=self.adapter.particles, optimizers=())
            elif mode == 'fork':
                # The seeded constructors above consumed the same random draws as a
                # fresh cohort, so the critic is the one a fresh run would start
                # with. Every adapter tensor is then replaced by the parent's.
                native = self.adapter.load_export(fork.path, model_identity=runtime.identity)
                if native['weights'] != 'live' or native['step'] != parent['completed_steps']:
                    raise ValueError('parent RAW native metadata differs from its sidecar')
                imported = {k: v.detach().clone() for k, v in self.adapter.state_dict().items()}
                if trained_critic is not None:
                    critic.load_state_dict(trained_critic, strict=True)
                receipt = dict(schema=FORK_SCHEMA, policy=policy.POLICIES['anima'], product='anima',
                    cohort_id=cohort_id, completed_steps=0, restored_from=fork.sha256,
                    inherited_steps=parent['inherited_steps'], seed=seed, source_identity=self.sources,
                    parent=parent, adapter=dict(law='parent-RAW-strict', sha256=state_sha(imported)),
                    critic=dict(law='seeded-constructor' if trained_critic is None else 'parent-FULL',
                                sha256=state_sha(critic.state_dict()),
                                **({} if trained_critic is None else dict(FULL_sha256=critic_from.sha256))),
                    optimizers='fresh', selection='raw', ema_decay=None)
            # Resume does not call initialize. Reuse the saved receipt unchanged.
            self.initialization = deepcopy(receipt)
            original = self._attachment.attach(self.adapter)
            backend_type = ImageFieldBackend if architecture else ReceiptBackend
            self.backend = backend_type(original, self.initialization, self.sources)
            paired = joint or joint2 or paired_spectral_norm is not None
            rows = ImageFieldRows(self.responses, paired=paired) if architecture else self.responses
            # This is the first optimizer construction, after fresh scoped init.
            if joint2:
                from particle_sliders.joint2_game import Joint2Game
                # Joint2Game reads the shared-net branches from the slider that owns them.
                self.backend.slider = self.adapter
                self.game = Joint2Game(self.backend, rows, critic,
                    particles=self.adapter.particles, preset=preset, optimizer_dense_profile='recipe',
                    response_domain='continuous_field', batch_size=batch_size, seed=seed,
                    total_steps=total_steps, response_scale=response_scale, sigma=sigma,
                    sampling='balanced', recipe_overrides=learning_rates)
            else:
                self.game = ConditionalParticleGAN(self.backend, rows, critic,
                    particles=self.adapter.particles, preset=preset,
                    optimizer_dense_profile='auto' if preset == 'bispf_optimized' else 'recipe',
                    response_domain='continuous_field', batch_size=batch_size, seed=seed,
                    total_steps=total_steps, response_scale=response_scale, sigma=sigma,
                    sampling='balanced', recipe_overrides=learning_rates)
            if mode == 'resume':
                self.game.load_state_dict(packet['game'])
                if not equal_state(self.game.state_dict(), packet['game']):
                    raise RuntimeError('strict complete game/optimizer/RNG restore equality failed')
            self.directory.mkdir(parents=True, exist_ok=False)
            parent_fd = os.open(self.directory.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(parent_fd)
            finally:
                os.close(parent_fd)
            write_json(self.directory / 'initialization.json', self.initialization)
            # A new explicit entry writes its current state before any update.
            # On resume the number remains the inherited cursor; no update replay.
            if mode == 'fork' and not equal_state(dict(self.adapter.state_dict()), imported):
                raise RuntimeError('optimizer construction changed the imported parent weights')
            self.entry_FULL = self.save()
            self.entry_RAW = self.export(self.directory / f'RAW{self.step:06d}.safetensors')
            if mode == 'fork':
                # Lineage metadata differs. Every exported tensor must not.
                ours, theirs = load_file(self.entry_RAW.path), load_file(fork.path)
                if not equal_state(ours, theirs):
                    raise RuntimeError('child RAW0 tensors differ from the parent RAW')
                write_json(self.directory / 'fork.json', dict(schema=FORK_SCHEMA,
                    parent=asdict(fork), child_RAW=asdict(self.entry_RAW),
                    child_FULL=asdict(self.entry_FULL), tensors=len(ours),
                    tensors_sha256=state_sha(ours), equal=True,
                    inherited_steps=parent['inherited_steps']))
        except BaseException as error:
            try:
                self.close()
            except BaseException as cleanup:
                raise BaseExceptionGroup('Anima entry and cleanup failed', [error, cleanup])
            raise

    def update(self):
        if self._attachment.closed or self._attachment.closing:
            raise RuntimeError('training owner is closed')
        return super().update()

    def save(self):
        self.responses.identity()
        packet = dict(schema=FULL_SCHEMA, profile=PROFILE, cohort_id=self.cohort_id,
            options=deepcopy(self.options), sources=deepcopy(self.sources),
            initialization=deepcopy(self.initialization), game=self.game.state_dict(), ema_decay=None)
        path = self.directory / f'FULL{self.step:06d}.pt'
        _write_new(path, lambda stream: torch.save(packet, stream))
        return file_pin(path)

    def restore(self, path):
        raise ValueError('restore only through explicit open_training(mode="resume", resume=Checkpoint(...))')

    def export(self, path):
        # Reuse original native export law/normalization and RAW state format.
        path = Path(path)
        if any(p.exists() for p in (path, path.with_suffix('.engine.json'), path.with_suffix('.scoped.json'))):
            raise FileExistsError('new RAW and sidecar paths required')
        sha = super().export(path)
        # The original native exporter owns format/math; this new API also
        # makes its RAW and original sidecar durable before publishing ours.
        for artifact in (path, path.with_suffix('.engine.json')):
            with artifact.open('rb') as stream:
                os.fsync(stream.fileno())
        sidecar = dict(schema=RAW_SCHEMA, profile=PROFILE, sources=deepcopy(self.sources),
            initialization=deepcopy(self.initialization), options=deepcopy(self.options),
            cohort_id=self.cohort_id, native_RAW_sha256=sha, completed_steps=self.step,
            model_identity=deepcopy(self._frozen_identity['runtime']),
            cache_identity=deepcopy(self._frozen_identity), selection='raw', ema_decay=None,
            historical_LR_measurement_transferred=False, quality_qualified=False)
        if self.initialization['schema'] == FORK_SCHEMA:
            inherited = self.initialization['inherited_steps']
            sidecar['lineage'] = dict(parent_RAW_sha256=self.initialization['restored_from'],
                inherited_steps=inherited, total_steps=inherited + self.step)
        write_json(Path(path).with_suffix('.scoped.json'), sidecar)
        return file_pin(path)

    def close(self):
        owner = getattr(self, '_attachment', None)
        if owner is not None:
            owner.close()
