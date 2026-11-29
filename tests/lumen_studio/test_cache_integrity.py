from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import torch

from lumen_studio import cache
from lumen_studio.contracts import digest
from lumen_studio.dataset import compile_manifest


def one_row_manifest():
    manifest = compile_manifest("dev")
    manifest["rows"] = manifest["rows"][:1]
    manifest["sha256"] = digest({k: v for k, v in manifest.items() if k != "sha256"})
    return manifest


def test_concurrent_tensor_writers_publish_complete_files(tmp_path, monkeypatch):
    path = tmp_path / "shared.pt"
    barrier = Barrier(2)
    save = torch.save

    def concurrent_save(values, destination):
        save(values, destination)
        barrier.wait(timeout=5)

    monkeypatch.setattr(torch, "save", concurrent_save)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda n: cache.save_tensor_file(path, torch.tensor(n)), [1, 2]))
    assert torch.load(path, weights_only=True).item() in (1, 2)
    assert list(tmp_path.iterdir()) == [path]


def test_concurrent_runs_share_verifiable_neutral_tensors(tmp_path, monkeypatch):
    from conftest import TinyRuntime

    manifest = one_row_manifest()
    target = tmp_path / "targets/candlelit"
    barrier = Barrier(2)
    save = cache._save_cached_tensor

    def racing_save(path, values, indexed_hash=None):
        if path.parent.name == "neutral-cache":
            barrier.wait(timeout=15)
        return save(path, values, indexed_hash)

    monkeypatch.setattr(cache, "_save_cached_tensor", racing_save)
    runtimes = [TinyRuntime(), TinyRuntime()]
    runtimes[0].scheduler(10)  # Load Diffusers before starting the worker threads.
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            runs = [pool.submit(cache.prepare_targets, runtime, manifest, "candlelit", target / str(i))
                    for i, runtime in enumerate(runtimes)]
            for run in runs:
                run.result()
        for entry in (tmp_path / "targets/neutral-cache").glob("*.pt"):
            records, _ = cache._cached_tensor(entry)
            assert len(records) == 10
    finally:
        for runtime in runtimes:
            runtime.close()


def test_resume_preserves_index_hash_and_rebuilds_changed_target(tiny, tmp_path):
    manifest = one_row_manifest()
    directory = tmp_path / "targets/candlelit/dev"
    index = cache.prepare_targets(tiny, manifest, "candlelit", directory)
    first = directory / index["shards"][0]["path"]
    first.with_suffix(".sha256").unlink()  # Pre-receipt caches already have indexed hashes.
    calls = len(tiny.calls)
    assert cache.prepare_targets(tiny, manifest, "candlelit", directory)["shards"] == index["shards"]
    assert len(tiny.calls) == calls
    with first.open("ab") as stream:
        stream.write(b"changed bytes")
    rebuilt = cache.prepare_targets(tiny, manifest, "candlelit", directory)
    assert len(tiny.calls) > calls
    assert rebuilt["shards"][0]["sha256"] == cache.file_hash(first)
    assert not first.read_bytes().endswith(b"changed bytes")


def test_damaged_or_unverified_shared_neutrals_are_regenerated(tiny, tmp_path):
    manifest = one_row_manifest()
    source = tmp_path / "targets/candlelit/dev"
    cache.prepare_targets(tiny, manifest, "candlelit", source)
    original_calls = len(tiny.calls)
    neutral = sorted((tmp_path / "targets/neutral-cache").glob("*.pt"))
    assert len(neutral) == 2
    neutral[0].write_bytes(b"invalid")
    neutral[1].with_suffix(".sha256").unlink()  # Legacy shared neutral without a receipt.
    neutral[1].write_bytes(b"invalid")
    tiny.calls.clear()
    cache.prepare_targets(tiny, manifest, "candlelit", source.parent / "rebuild")
    assert len(tiny.calls) == original_calls
    tiny.calls.clear()
    cache.prepare_targets(tiny, manifest, "candlelit", source.parent / "reuse")
    assert 0 < len(tiny.calls) < original_calls
