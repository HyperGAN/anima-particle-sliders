from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/paired-transfer"))
from lumen_studio.edit_coordinate_critic import EditCoordinateCritic
from response_units import ARMS, BASE, HIGH, HIGH_SHUFFLED, LARGE, LARGE_NULL, PLAIN_NULL, LOW, NOISE, SHUFFLED, check_units, settings, train_rms


def test_matching_units_and_noise_separates_the_factors():
    cells = {arm: settings(arm, .02) for arm in ARMS}
    assert cells[HIGH]["physical_noise"] == cells[BASE]["physical_noise"] == .15
    assert cells[NOISE]["physical_noise"] == cells[LOW]["physical_noise"] == .02
    assert cells[HIGH]["response_scale"] == cells[LOW]["response_scale"] == .02
    assert cells[BASE]["response_scale"] == cells[NOISE]["response_scale"] == 1.
    for arm, null in ((HIGH,HIGH_SHUFFLED),(LOW,SHUFFLED)):
        assert cells[arm] | {"critic": cells[null]["critic"]} == cells[null]
        assert cells[arm]["critic"] != cells[null]["critic"]
    assert cells[LARGE]["response_scale"] == cells[LARGE_NULL]["response_scale"] == 10.
    assert cells[LARGE]["sigma"] == .015
    assert cells[BASE] | {"critic":cells[PLAIN_NULL]["critic"]} == cells[PLAIN_NULL]
    assert cells[HIGH]["sigma"] == 7.5
    for value in (0, 1e-5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            settings(LOW,value)


@pytest.mark.parametrize("arm", [HIGH,LOW,SHUFFLED,LARGE,LARGE_NULL,PLAIN_NULL])
def test_preflight_uses_physical_noise_and_preserves_rng_and_critic(arm):
    rng = torch.Generator().manual_seed(238)
    cache = []
    for _ in range(10):
        field = torch.randn(1,8,1,4,4,generator=rng)
        cache.append({"neutral":field,"positive":field+.022*torch.randn(field.shape,generator=rng)})
    rms = train_rms(cache)
    cfg = settings(arm,rms)
    critic = EditCoordinateCritic(8,cfg["response_scale"],mode=cfg["critic"],edit_rms=rms,sigma=cfg["sigma"])
    game = SimpleNamespace(critic=critic, sigma=cfg["sigma"], response_scale=cfg["response_scale"],device="cpu")
    state = {k:v.clone() for k,v in critic.state_dict().items()}
    rng_state = torch.get_rng_state()
    measured = check_units(game,cache,cfg)
    assert measured["max_field_abs_error"] < 1e-6 and measured["max_logit_abs_error"] < 1e-6
    assert measured["normalized_to_plain_sample_norm"] == pytest.approx(1/(10. if arm in (LARGE,LARGE_NULL) else rms), rel=1e-5)
    assert torch.equal(rng_state,torch.get_rng_state()) and critic.training
    assert all(torch.equal(state[k],v) for k,v in critic.state_dict().items())
