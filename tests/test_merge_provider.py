from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lumen_studio import merge_provider


@pytest.mark.parametrize("fail", [False, True])
def test_worker_merge_preserves_existing_mixer_on_success_or_failure(monkeypatch, tmp_path, fail):
    mixer = SimpleNamespace(handles=[], adapters={"__merge_00": object()}, strengths={"__merge_00": .4})
    initial = (mixer.adapters.copy(), mixer.strengths.copy())
    handle = Mock()
    def add(name, adapter):
        if not mixer.handles:
            mixer.handles.append(handle)
        mixer.adapters[name] = adapter
        mixer.strengths[name] = 0.
    mixer.add = add
    runtime = SimpleNamespace(mixer=mixer)
    monkeypatch.setattr(merge_provider, "load_for_runtime", lambda runtime, path: path)
    seen = []
    def fit(runtime, scales, prompt, seed, width, height, output, progress):
        assert [mixer.adapters[name] for name in scales] == ["a", "b"]
        assert list(scales.values()) == [-.5, 1.2]
        seen.append((prompt, seed, width, height, output))
        if fail:
            raise ValueError("bad checkpoint")
        return {"alpha": 1.}, None
    monkeypatch.setattr(merge_provider, "fit", fit)
    req = {"model": "anima-2b", "sources": [{"path":"a", "weight":-.5},{"path":"b", "weight":1.2}],
           "output": str(tmp_path/"out.safetensors"), "options": {"prompt":"scene", "seed":882, "width":832,"height":1216}}
    with merge_provider.use_runtime(runtime):
        if fail:
            with pytest.raises(ValueError, match="bad checkpoint"):
                merge_provider.merge(req)
        else:
            assert merge_provider.merge(req) == {"method":"particle_union_v3", "scores":{"alpha":1.}}
    assert seen == [("scene", 882, 832, 1216, Path(req["output"]))]
    handle.remove.assert_called_once_with()
    assert (mixer.adapters,mixer.strengths) == initial
