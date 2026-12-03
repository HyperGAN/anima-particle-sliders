"""Explicit Anima ParticleGAN training binding; GPU/runtime admission stays external.

The product owns its frozen runtime, cache, critic architecture and routed
adapter. The installed particle_sliders package owns every GAN update,
optimizer, constraint, sampler and resumable training packet.
"""
from copy import deepcopy
import hashlib
import math
import os
from pathlib import Path

import torch
from torch import nn
from particlegan.recipes import DEFAULT_RECIPE

from particle_sliders.engine import ConditionalParticleGAN
from particle_sliders.backends import PreparedResponse, ResponseRow

from lumen_studio.response_binding import AnimaRuntimeResponseAdapter

from .cache import TargetCache, save_tensor_file
from .contracts import atomic_json, digest, file_hash
from .particles import ParticleAdapter
from .provenance import cache_runtime_compatibility
from .learning_rates import recipe_learning_rates
from .numerical_profiles import require_numerical_profile


class CachedResponses:
    """Lazy, content-bound native velocity fields from the existing TargetCache.

    Conditions are pooled neutral embeddings, normalized native time, denoise
    position, frozen trajectory choice and the +1 training endpoint. No row ID,
    seed, definition ID or character ID is presented to the critic.
    """

    def __init__(self, cache, runtime, variation, *, numerical_profile=None):
        self.runtime = runtime
        runtime_identity = deepcopy(runtime.identity)
        self._num_train_timesteps = float(runtime.pipe.scheduler.config.num_train_timesteps)
        if not math.isfinite(self._num_train_timesteps) or self._num_train_timesteps <= 0:
            raise ValueError('ParticleGAN requires a finite positive native timestep scale')
        approved_index = deepcopy(cache.index)
        identity = approved_index['identity']
        self._numerical_profile = numerical_profile
        if numerical_profile is not None:
            if runtime.device.type != 'cuda':
                raise ValueError('Anima native numerical profile requires an admitted CUDA runtime')
            profile = require_numerical_profile(numerical_profile)
            if identity.get('numerical_profile') != profile:
                raise ValueError('Anima teacher cache numerical profile differs; regenerate teachers')
        elif identity.get('numerical_profile') is not None:
            raise ValueError('Anima teacher cache requires its explicit numerical_profile')
        if identity.get('split') != 'train' or identity.get('variation') != variation:
            raise ValueError('ParticleGAN requires the matching training cache')
        if len(cache) < 2:
            raise ValueError('ParticleGAN requires at least two frozen response rows')
        self.compatibility = cache_runtime_compatibility(
            getattr(runtime, 'model_dir', None), identity['model'], runtime_identity,
            approved_index['fingerprint'])
        # TargetCache historically trusts its path strings. Resolve and contain
        # every path before reading bytes, including symlinks and absolute paths.
        root = cache.directory.resolve()
        self._shard_files = {}
        for shard in approved_index['shards']:
            relative = Path(shard['path'])
            path = (root / relative).resolve()
            if relative.is_absolute() or '..' in relative.parts or not path.is_relative_to(root):
                raise ValueError('ParticleGAN target shard path escapes the cache directory')
            with path.open('rb') as file:
                before = self._file_identity(os.fstat(file.fileno()))
                if (root / relative).resolve() != path or self._file_identity(path.stat()) != before:
                    raise ValueError('ParticleGAN target shard changed during verification: ' + shard['path'])
                if self._hash_open_file(file) != shard['sha256']:
                    raise ValueError('Corrupt ParticleGAN target shard: ' + shard['path'])
                if (self._file_identity(os.fstat(file.fileno())) != before
                        or (root / relative).resolve() != path or self._file_identity(path.stat()) != before):
                    raise ValueError('ParticleGAN target shard changed during verification: ' + shard['path'])
            self._shard_files[shard['path']] = dict(path=path, stat=before, sha256=shard['sha256'])
        # Own a private verified reader. A caller changing its mutable cached
        # records/offsets/index cannot silently change this game's frozen law.
        if type(cache.max_shards) is not int or cache.max_shards < 1:
            raise ValueError('ParticleGAN cache requires a positive bounded shard capacity')
        self._cache = TargetCache(root, verify=False, max_shards=cache.max_shards)
        if self._cache.index != approved_index:
            raise ValueError('ParticleGAN target cache index differs from its committed bytes')
        self._index = deepcopy(self._cache.index)
        self._offsets = deepcopy(self._cache.offsets)
        if 'input_fingerprint' in self._index:
            input_hash = digest(self._index['identity'])
            if (input_hash != self._index['input_fingerprint']
                    or digest(dict(input=input_hash, shards=self._index['shards'])) != self._index['fingerprint']):
                raise ValueError('ParticleGAN target index fingerprint differs from its shard manifest')
        self._identity = dict(schema='anima-engine-cache-v1', index=deepcopy(self._index),
            runtime=runtime_identity, teacher_runtime_compatibility=self.compatibility,
            native_timestep_scale=self._num_train_timesteps,
            cache_implementation_sha256=file_hash(Path(__file__).with_name('cache.py')),
            condition_features='mean-neutral-embedding,time,position,trajectory,scale+1')
        record = self._read_record(0)
        self.response_shape = tuple(record['positive'].shape)
        self.embedding_width = int(record['embedding'].shape[-1])
        self._validate(record)

    def __len__(self):
        return len(self._offsets)

    @property
    def cache(self):
        """Detached diagnostic snapshot; never expose the mutable live reader."""
        self._guard_index()
        return deepcopy(self._cache)

    def identity(self):
        self._guard_index()
        return deepcopy(self._identity)

    def _guard_index(self):
        if self._numerical_profile is not None:
            if require_numerical_profile(self._numerical_profile) != self._index['identity']['numerical_profile']:
                raise ValueError('Anima numerical profile changed after cache admission')
        if self._cache.index != self._index or self._cache.offsets != self._offsets:
            raise ValueError('ParticleGAN frozen cache identity or record ordering changed')
        try:
            runtime_changed = (self.runtime.identity != self._identity['runtime']
                or float(self.runtime.pipe.scheduler.config.num_train_timesteps) != self._num_train_timesteps)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError('ParticleGAN runtime identity or native timestep scale changed') from exc
        if runtime_changed:
            raise ValueError('ParticleGAN runtime identity or native timestep scale changed')

    @staticmethod
    def _file_identity(stat):
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    @staticmethod
    def _hash_open_file(file):
        return hashlib.file_digest(file, 'sha256').hexdigest()

    def _check_shard_file(self, key, file=None):
        expected = self._shard_files[key]
        named = self._cache.directory / key
        try:
            if named.resolve() != expected['path'] or self._file_identity(named.stat()) != expected['stat']:
                raise ValueError('ParticleGAN frozen target shard changed: ' + key)
            if file is not None and self._file_identity(os.fstat(file.fileno())) != expected['stat']:
                raise ValueError('ParticleGAN frozen target shard changed: ' + key)
        except OSError as exc:
            raise ValueError('ParticleGAN frozen target shard unavailable or changed: ' + key) from exc
        return expected['path']

    def _read_record(self, index):
        self._guard_index()
        shard, position = self._offsets[index]
        key = shard['path']
        path = self._check_shard_file(key)
        if key not in self._cache.shards:
            try:
                with path.open('rb') as file:
                    self._check_shard_file(key, file)
                    if self._hash_open_file(file) != self._shard_files[key]['sha256']:
                        raise ValueError('Corrupt ParticleGAN target shard: ' + key)
                    self._check_shard_file(key, file)
                    file.seek(0)
                    data = torch.load(file, map_location='cpu', weights_only=True)
                    self._check_shard_file(key, file)
                self._check_shard_file(key)
            except OSError as exc:
                raise ValueError('ParticleGAN frozen target shard unavailable or changed: ' + key) from exc
            if data['fingerprint'] != self._index.get('input_fingerprint', self._index['fingerprint']):
                raise ValueError('Shard identity differs from frozen ParticleGAN cache')
            self._cache.shards[key] = data
            if len(self._cache.shards) > self._cache.max_shards:
                self._cache.shards.popitem(last=False)
        self._cache.shards.move_to_end(key)
        data = self._cache.shards[key]
        record = {**data['records'][position], 'embedding': data['embedding'],
                  'row': data['row'], 'seed': data['seed']}
        self._check_shard_file(key)
        return record

    def _validate(self, record):
        if len(self.response_shape) != 5 or self.response_shape[0] != 1 or self.response_shape[2] != 1:
            raise ValueError('Anima ParticleGAN requires genuine native [1,C,1,H,W] fields')
        for name in ('latent', 'positive', 'neutral'):
            value = record[name]
            if tuple(value.shape) != self.response_shape or value.requires_grad or not torch.isfinite(value).all():
                raise ValueError('ParticleGAN cache has a malformed native ' + name)
        embedding = record['embedding']
        if (embedding.ndim != 3 or embedding.shape[0] != 1 or embedding.shape[1] < 1
                or embedding.shape[-1] != self.embedding_width or embedding.requires_grad
                or not torch.isfinite(embedding).all()):
            raise ValueError('ParticleGAN requires frozen finite neutral token embeddings')
        timestep = float(record['timestep'])
        if not 0 <= timestep <= self._time_scale():
            raise ValueError('ParticleGAN cache time must be a native scheduler timestep')
        if record['trajectory'] not in ('neutral', 'positive') or not 0 <= record['position'] < 10:
            raise ValueError('ParticleGAN cache path or denoise position is invalid')

    def _time_scale(self):
        return self._num_train_timesteps

    def __getitem__(self, index):
        record = self._read_record(index)
        self._validate(record)
        device = self.runtime.device
        clone = lambda value: value.detach().to(device=device).clone()
        # These teachers were evaluated at this exact latent/time with all
        # adapters disabled. They are read, never recomputed under a live mix.
        row = ResponseRow(neutral=clone(record['embedding']), positive=None, negative=None,
            latent=clone(record['latent']),
            timestep=torch.tensor(float(record['timestep']), device=device), scale=1., guidance=1.)
        return PreparedResponse(row, clone(record['positive']), clone(record['neutral']))

    def conditions(self, indices):
        values = []
        for index in indices.tolist():
            record = self._read_record(index)
            self._validate(record)
            context = record['embedding'].float().mean(dim=1).squeeze(0)
            extra = context.new_tensor([float(record['timestep']) / self._time_scale(),
                record['position'] / 9., float(record['trajectory'] == 'positive'), 1.])
            values.append(torch.cat((context, extra)))
        return torch.stack(values)


class NativeFieldCritic(nn.Module):
    """Conditional local-patch critic with official ParticleGAN-compatible weights.

    Anima has one time plane. Unfolding only inside the critic retains native
    fields at the ParticleGAN penalty boundary. The critic uses rank-two
    Linear parameters.
    """

    def __init__(self, channels, condition_width, width=32):
        super().__init__()
        self.field = nn.Sequential(nn.Linear(channels * 9, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU())
        self.context = nn.Sequential(nn.Linear(condition_width, width), nn.SiLU())
        self.logits = nn.Sequential(nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, response, condition):
        patches = torch.nn.functional.unfold(response.squeeze(2), kernel_size=3, padding=1).transpose(1, 2)
        field = self.field(patches).mean(dim=1)
        return self.logits(torch.cat((field, self.context(condition)), dim=1)).squeeze(-1)


class EngineTrainer:
    """Callable training entrypoint for an already admitted and loaded runtime.

    It never loads a model, launches a GPU job or dispatches coordinator work.
    Archived Trainer/Game remain a separate historical reproduction interface.
    """

    def __init__(self, runtime, cache, directory, variation, *, seed=7, batch_size=2,
                 total_steps=100, response_scale=1., sigma=1., critic_width=32,
                 native_admission=None, lr=None, d_lr_mult=None, prior_lr_mult=None,
                 numerical_profile=None):
        from .core_source import verify_core
        verify_core()
        learning_rates = recipe_learning_rates(lr=lr, d_lr_mult=d_lr_mult,
                                               prior_lr_mult=prior_lr_mult)
        self.runtime, self.variation = runtime, variation
        self.directory = Path(directory)
        self.responses = CachedResponses(cache, runtime, variation, numerical_profile=numerical_profile)
        self._frozen_identity = self.responses.identity()
        self._native_admission, self._native_admitted = native_admission, False
        if runtime.device.type != 'cpu' and not callable(native_admission):
            raise ValueError('Native ParticleGAN updates require an external admission callback with verified teacher parity')
        if variation in runtime.mixer.adapters:
            raise ValueError('ParticleGAN requires its own adapter name in the admitted runtime')
        devices = [runtime.device.index or 0] if runtime.device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            self.adapter = ParticleAdapter(runtime.transformer).to(runtime.device)
            critic = NativeFieldCritic(self.responses.response_shape[1],
                self.responses.embedding_width + 4, critic_width).to(runtime.device)
        runtime.mixer.add(variation, self.adapter)
        try:
            self.backend = AnimaRuntimeResponseAdapter(runtime, self.adapter, variation)
            self.game = ConditionalParticleGAN(self.backend, self.responses, critic,
                particles=self.adapter.particles, preset=DEFAULT_RECIPE, optimizer_dense_profile='recipe',
                response_domain='continuous_field', batch_size=batch_size, seed=seed,
                total_steps=total_steps, response_scale=response_scale, sigma=sigma,
                sampling='balanced', recipe_overrides=learning_rates)
            self.directory.mkdir(parents=True, exist_ok=True)
            if (self.directory / 'engine-resume.pt').exists():
                self.restore(self.directory / 'engine-resume.pt')
        except BaseException:
            self.close()
            raise

    @property
    def step(self):
        return self.game.completed_steps

    @property
    def cache(self):
        return self.responses.cache

    def update(self):
        self._admit_native_update()
        return self.game.step()

    def _admit_native_update(self):
        if self.runtime.device.type == 'cpu' or self._native_admitted:
            return
        request = dict(model_identity=deepcopy(self._frozen_identity['runtime']),
            cache_fingerprint=self._frozen_identity['index']['fingerprint'],
            response_shape=list(self.responses.response_shape))
        admitted = self._native_admission(deepcopy(request))
        if admitted is not True:
            raise ValueError('External native admission must verify exact model/cache teacher parity')
        atomic_json(self.directory / 'engine-admission.json', dict(request, external_admission=True))
        self._native_admitted = True

    def save(self):
        """Save the shared core's exact optimizer/sampler/constraint/RNG packet."""
        save_tensor_file(self.directory / 'engine-resume.pt', self.game.state_dict())

    def restore(self, path):
        packet = torch.load(path, map_location='cpu', weights_only=True)
        self.game.load_state_dict(packet)

    def export(self, path):
        """Native portable live weights, usable by the existing inference paths."""
        path = Path(path)
        self.responses.identity()  # Reject changes to the frozen index/order.
        config = self.game.state_dict()['config']  # Reject incomplete failed updates before writing.
        frozen_index = self._frozen_identity['index']
        normalization = dict(method='native-field-scalar-scale',
            response_scale=self.game.response_scale, cache_fingerprint=frozen_index['fingerprint'])
        if self.responses._numerical_profile is not None:
            normalization['numerical_profile'] = deepcopy(frozen_index['identity']['numerical_profile'])
        sha = self.adapter.export(path, model_identity=self._frozen_identity['runtime'],
            normalization=normalization,
            manifest_hash=frozen_index['identity']['manifest_sha256'], step=self.step)
        atomic_json(path.with_suffix('.engine.json'), dict(schema='anima-engine-export-v1',
            sha256=sha, weights='live', completed_steps=self.step,
            objective=config['objective'],
            shared_training_config_sha256=digest(config),
            quality_qualified=False))
        return sha

    def close(self):
        if self.runtime.mixer.adapters.get(self.variation) is getattr(self, 'adapter', None):
            self.runtime.mixer.adapters.pop(self.variation)
            self.runtime.mixer.strengths.pop(self.variation, None)
