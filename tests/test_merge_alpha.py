import json
from contextlib import contextmanager
from types import SimpleNamespace

import particle_slider_merging as merging
import pytest
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn

from lumen_studio import merge_alpha, particle_merge


@pytest.mark.parametrize("judge_available", [True, False])
def test_finished_image_alpha_is_baked_into_the_saved_merge(tmp_path, monkeypatch, judge_available):
    monkeypatch.setenv("NANOGPT_API_KEY", "test" if judge_available else "")

    class Mixer:
        def __init__(self):
            self.adapters = {name: SimpleNamespace(names=["projection"],
                              branches=[SimpleNamespace(down=nn.Linear(8, 8))], particles=torch.zeros(1, 4)) for name in ("a", "b")}
            self.strengths = {}

        def add(self, key, adapter):
            self.adapters[key] = adapter
            self.strengths[key] = 0.0

        @contextmanager
        def scales(self, values):
            original = self.strengths
            self.strengths = values.copy()
            try:
                yield
            finally:
                self.strengths = original

    mixer = Mixer()
    strengths = {"a": 1.0, "b": -0.5}
    rendered = []

    def render(prompt, seed, *, width, height, steps):
        assert (prompt, width, height, steps) == ("Portrait", 512, 768, 10)
        value = 0 if not mixer.strengths else 250
        if "__merge_alpha" in mixer.strengths:
            value = round(mixer.adapters["__merge_alpha"].branches[0].up.weight.item())
        rendered.append((seed, value))
        return Image.new("RGB", (1, 1), (value, 0, 0))

    class Judge:
        def _decide(self, images, state, questions):
            from io import BytesIO

            def red(image):
                with Image.open(BytesIO(image.raw)) as png:
                    return png.getpixel((0, 0))[0]

            off, rack, on = map(red, images)
            assert (off, rack) == (0, 250)
            return {"effect": min(on / 150, 1.0)}

    def integrity(record):
        with Image.open(record.path) as png:
            value = png.getpixel((0, 0))[0]
        return {"status": "fail" if value == 200 else "pass"}

    def branch(weight):
        up = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            up.weight.fill_(weight)
        return nn.ModuleDict({"up": up})

    runtime = SimpleNamespace(device="cpu", identity={}, mixer=mixer, render=render)
    monkeypatch.setattr(particle_merge, "collect", lambda *_: ([torch.zeros(2, 16, 1)], None))
    monkeypatch.setattr(merging, "weighted_centers", lambda *_: torch.zeros(1, 4))
    monkeypatch.setattr(merging, "attention_mass", lambda *_: torch.ones(1))
    monkeypatch.setattr(merging, "fit_branch", lambda *_: (
        branch(100), torch.tensor([1., 1., 1.]), (torch.ones(3), torch.ones(3))))
    monkeypatch.setattr(particle_merge, "check_export", lambda *_: [1.0, 1.0, 1.0])
    monkeypatch.setattr(particle_merge, "load_for_runtime", lambda _, path: particle_merge.MergedAdapter(
        ["projection"], torch.zeros(1, 4), [branch(load_file(path)["branches.0.up.weight"].item())]))
    monkeypatch.setattr(merge_alpha, "JevJudge", lambda *_: Judge())
    monkeypatch.setattr(merge_alpha, "FrameIntegrity", lambda *_, **__: SimpleNamespace(check=integrity))

    checkpoint = tmp_path / "final.safetensors"
    scores, _ = particle_merge.fit(runtime, strengths, "Portrait", 42, 512, 768, checkpoint, lambda *_: None)

    with safe_open(checkpoint, framework="pt") as saved:
        header = json.loads(saved.metadata()["anima"])
        assert saved.get_tensor("branches.0.up.weight").item() == (150.0 if judge_available else 100.0)
        assert header["merge_alpha"] == (1.5 if judge_available else 1.0)
        assert header["merge_scores"]["merge_alpha"] == scores["merge_alpha"]
        search = header["merge_scores"]["merge_alpha_search"]
        if judge_available:
            assert search["status"] == "pass"
            assert search["selected_alpha"] == 1.5
            assert search["case_seeds"] == [46, 47]
            assert {r["alpha"]: r["status"] for r in search["trials"]}[2.0] == "fail"
            assert rendered.count((46, 0)) == rendered.count((47, 0)) == 1
            assert rendered.count((46, 250)) == rendered.count((47, 250)) == 1
        else:
            assert search["status"] == "unmeasured"
            assert search["selected_alpha"] is None
            assert rendered == []
    assert set(mixer.adapters) == {"a", "b"}
    assert mixer.strengths == {}
