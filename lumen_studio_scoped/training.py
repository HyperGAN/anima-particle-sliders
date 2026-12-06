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
from particlegan.recipes import DEFAULT_RECIPE
from safetensors.torch import load_file

from particle_sliders.lifecycle import native_cleanup
from lumen_studio.pair_relation import LearnedPairRelation
from lumen_studio.shared_displacement import FIELD_RESIDUALS
from lumen_studio.edit_coordinate_critic import WEIGHTED_SCALARS, EditCoordinateCritic, MODES as EDIT_CRITICS
from lumen_studio.response_binding import AnimaRuntimeResponseAdapter
from particle_sliders.engine import ConditionalParticleGAN
from lumen_studio.comparison import ARCHITECTURES, V2, ComparisonCritic, PairedFormCritic
from lumen_studio.core_source import verify_core, verify_comparison_core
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


def source_identity(architecture=None):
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
        sources["comparison_core"] = verify_comparison_core()
        sources["comparison"] = source_record(comparison.__file__)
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
    def __init__(self, native, *, paired=False, include_timestep=False):
        self.paired = paired
        self.include_timestep = include_timestep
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
            pairs = torch.cat([torch.cat((r.target.flatten(1), r.neutral.flatten(1)), dim=1) for r in rows])
            if self.include_timestep:
                time = torch.stack([r.row.timestep.reshape(()) for r in rows]) / self.native._time_scale()
                pairs = torch.cat((pairs,time[:,None].to(pairs)),dim=1)
            return pairs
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
                 prior_lr_mult=None, numerical_profile=None, ema_decay=None, preset=DEFAULT_RECIPE, architecture=None,
                 paired_spectral_norm=None, pair_width=128, pair_coordinates="absolute", pair_trial="baseline"):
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
        if preset not in (DEFAULT_RECIPE, "empf", "bispf_optimized"):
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
        # Off-diagonal cells use each component's original constructor seed sequence.
        crossed_generators = {
            "projection-with-quadratic": ("baseline", "shared-disp-g"),
            "caption-with-paired": ("shared-disp-g", "baseline"),
            "caption-scalar-gain": ("shared-scalar", "shared-disp-g"),
            **{name: ("shared-scalar", "shared-disp-g") for name in WEIGHTED_SCALARS},
            **{name: (name, "shared-disp-g") for name in FIELD_RESIDUALS},
        }
        quadratic_mode = "edit-quadratic" if pair_trial in ("projection-with-quadratic", "caption-scalar-gain", *WEIGHTED_SCALARS, *FIELD_RESIDUALS) else pair_trial
        if pair_trial not in ("baseline","cycle28-spectral","cycle28-first-matrix","spatial","stabilized","shuffle","scale","router","time","time-shuffle","sequence","pos-seq","pos-txt-attn","pos-txt-shuf","pos-tok-mod","pos-tok-null","caption-input","dual-spatial","dual-global","dual-bilinear","dual-bilinear-null","dual-precast","shared-disp-g","shared-disp-donor","shared-bilinear","shared-bilinear-null","shared-relation","shared-relation-null",*EDIT_CRITICS,*crossed_generators) or (pair_trial != "baseline" and paired_spectral_norm is not True):
            raise ValueError("New pair trials require the spectrally normalized paired critic")
        self.sources = source_identity(architecture)
        if quadratic_mode in EDIT_CRITICS:
            from lumen_studio import edit_coordinate_critic
            self.sources["edit_coordinate_critic"] = source_record(edit_coordinate_critic.__file__)
        if pair_trial in ("shared-relation","shared-relation-null"):
            from lumen_studio import pair_relation
            self.sources["pair_relation"] = source_record(pair_relation.__file__)
        if paired_spectral_norm is not None and (architecture != V2 or type(paired_spectral_norm) is not bool):
            raise ValueError("Paired-form critic requires the v2 generator and a boolean normalization choice")
        if (type(pair_width) is not int or not 1 <= pair_width <= 512 or pair_coordinates not in ("absolute", "edit")
                or (paired_spectral_norm is None and (pair_width != 128 or pair_coordinates != "absolute"))):
            raise ValueError("Invalid paired critic settings")
        if architecture is None:
            verify_core()
        else:
            if architecture not in ARCHITECTURES or preset != "unified_v17" or fork is not None:
                raise ValueError("Comparison requires a named architecture and fresh or resumed unified_v17")
            spec = ARCHITECTURES[architecture]
            self.options.update(architecture=architecture, critic_width=spec.critic_width, geometry=asdict(spec),
                                response_layout="single-frame-NCHW")
            if paired_spectral_norm is not None:
                geometry = dict(rank=spec.rank, particles=spec.particles, branch_width=spec.branch_width,
                                critic_width=pair_width, per_position=True, hidden_layers=2,
                                critic="paired-form-mlp", condition="target-neutral", spectral_norm=paired_spectral_norm and pair_trial != "cycle28-first-matrix")
                if pair_trial in ("shared-relation","shared-relation-null"):
                    geometry.update(critic="learned-pair-relation",relation_features=["signed","absolute","reference"])
                if quadratic_mode in EDIT_CRITICS:
                    energy, elements = 0., 0
                    for idx in range(len(cache)):
                        row = cache[idx]
                        difference = row['positive'].double() - row['neutral'].double()
                        energy += difference.square().sum().item()
                        elements += difference.numel()
                    if not elements or energy <= 0:
                        raise ValueError('The edit-coordinate training cache needs a nonzero observed edit')
                    edit_rms = math.sqrt(energy/elements)
                    geometry.update(critic='per-site-quadratic', coordinate_mode=quadratic_mode, hidden_layers=0,
                                    critic_width=difference.shape[1], training_edit_rms=edit_rms,
                                    feature_scale=math.hypot(edit_rms,sigma*response_scale),
                                    sample_normalization='all training field pairs')
                if pair_trial in FIELD_RESIDUALS:
                    geometry.update(neutral_field=pair_trial)
                if pair_trial in WEIGHTED_SCALARS:
                    geometry.update(site_reduction="half-uniform-half-reference-edit-energy",
                                    reference_alignment=WEIGHTED_SCALARS[pair_trial])
                if pair_trial in ("caption-scalar-gain", *WEIGHTED_SCALARS, *FIELD_RESIDUALS):
                    geometry.update(field_gain="one-learned-scalar", spatial_mask=False)
                if pair_coordinates != "absolute":
                    geometry["pair_coordinates"] = pair_coordinates
                if pair_trial != "baseline":
                    geometry["pair_trial"] = pair_trial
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
                trial_generator = "dual-spatial" if pair_trial in ("dual-bilinear","dual-bilinear-null") else pair_trial
                if pair_trial in ("shared-bilinear","shared-bilinear-null","shared-relation","shared-relation-null",*EDIT_CRITICS):
                    trial_generator="shared-disp-g"
                if pair_trial in crossed_generators:
                    trial_generator, critic_prefix = crossed_generators[pair_trial]
                self.adapter = ParticleAdapter(runtime.transformer, winner=architecture == V2,
                                               generator_variant=trial_generator if trial_generator in ("stabilized","scale","router","sequence","pos-seq","pos-txt-attn","pos-txt-shuf","pos-tok-mod","pos-tok-null","caption-input","dual-spatial","dual-global","dual-precast","shared-disp-g","shared-disp-donor","shared-scalar",*FIELD_RESIDUALS) else "baseline").to(runtime.device)
                if pair_trial == "shared-disp-donor":
                    # The toy supplies a fixed, independent neutral-only bank. Never
                    # include a reference field, positive caption or test-set caption.
                    donors = getattr(runtime,"toy_neutral_donors",None)
                    if not isinstance(donors,torch.Tensor) or donors.shape != (64,4,16) or not torch.isfinite(donors).all():
                        raise ValueError("The toy donor control requires 64 frozen independent neutral captions")
                    self.adapter.field_blend.donors.copy_(donors.detach())
                if pair_trial in crossed_generators:
                    # Both native constructors draw their initial weights on CPU. Consume
                    # the diagonal cell's generator draws before building the same critic.
                    torch.random.default_generator.manual_seed(seed)
                    ParticleAdapter(runtime.transformer, winner=True, generator_variant=critic_prefix)
                if quadratic_mode in EDIT_CRITICS:
                    critic = EditCoordinateCritic(self.responses.response_shape[1], response_scale,
                                                 mode=quadratic_mode, edit_rms=edit_rms, sigma=sigma,
                                                 weighting=WEIGHTED_SCALARS.get(pair_trial))
                elif pair_trial in ("shared-relation","shared-relation-null"):
                    critic = LearnedPairRelation(self.responses.response_shape[1],response_scale,width=pair_width,
                                                 shuffled=pair_trial=="shared-relation-null")
                elif paired_spectral_norm is not None:
                    critic = PairedFormCritic(self.responses.response_shape[1], response_scale,
                                              spectral_norm=paired_spectral_norm, width=pair_width,
                                              coordinates=pair_coordinates, spatial=pair_trial == "spatial",
                                              shuffle_neutral=pair_trial == "shuffle",
                                              reference_head={"dual-bilinear":"aligned","dual-bilinear-null":"shuffled",
                                                              "shared-bilinear":"aligned","shared-bilinear-null":"shuffled"}.get(pair_trial),
                                              time_mode={"time":"aligned","time-shuffle":"shuffled"}.get(pair_trial))
                elif architecture:
                    critic = ComparisonCritic(architecture, self.responses.response_shape)
                else:
                    critic = NativeFieldCritic(self.responses.response_shape[1], self.responses.embedding_width + 4, critic_width)
                critic = critic.to(runtime.device)
                if pair_trial in ("cycle28-spectral", "cycle28-first-matrix"):
                    from copy import deepcopy as copy_module
                    from torch.nn.utils import remove_spectral_norm
                    shadow = copy_module(critic)
                    weights = {}
                    for i in (0, 2, 4):
                        first = shadow.enc[i]
                        first(torch.zeros(1, first.in_features, device=runtime.device))
                        weights[str(i)] = first.weight.detach().clone()
                        weights[str(i) + ".bias"] = first.bias.detach().clone()
                        if pair_trial == "cycle28-first-matrix":
                            layer = remove_spectral_norm(critic.enc[i])
                            with torch.no_grad():
                                layer.weight.copy_(weights[str(i)])
                    self.spectral_study_initial = {"critic_first_effective": state_sha(weights)}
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
            if pair_trial in ("cycle28-spectral", "cycle28-first-matrix"):
                self.spectral_study_initial["generator"] = state_sha(self.adapter.state_dict())
            self.initialization = deepcopy(receipt)
            original = self._attachment.attach(self.adapter)
            backend_type = ImageFieldBackend if architecture else ReceiptBackend
            self.backend = backend_type(original, self.initialization, self.sources)
            rows = ImageFieldRows(self.responses, paired=paired_spectral_norm is not None,
                                  include_timestep=pair_trial in ("time","time-shuffle")) if architecture else self.responses
            # This is the first optimizer construction, after fresh scoped init.
            self.game = ConditionalParticleGAN(self.backend, rows, critic,
                particles=self.adapter.particles, preset=preset,
                optimizer_dense_profile='auto' if preset == 'bispf_optimized' else 'recipe',
                response_domain='continuous_field', batch_size=batch_size, seed=seed,
                total_steps=total_steps, response_scale=response_scale, sigma=sigma,
                sampling='balanced', recipe_overrides=learning_rates,
                **({"pg_source_profile": "release-0.16.2"} if architecture else {}))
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
