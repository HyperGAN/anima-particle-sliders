"""Matched response-unit and physical-noise controls for the native paired-field toy."""
import math

import torch
from lumen_studio.edit_coordinate_critic import EditCoordinateCritic

BASE = "units-baseline"
HIGH = "units-normalized-high"
NOISE = "units-noise-only"
LOW = "units-normalized-low"
SHUFFLED = "units-shuffled-low"
HIGH_SHUFFLED = "units-shuffled-high"
LARGE, LARGE_NULL = "units-large", "units-large-shuffled"
PLAIN_NULL = "units-plain-shuffled"
ARMS = (BASE, HIGH, NOISE, LOW, SHUFFLED, HIGH_SHUFFLED, LARGE, LARGE_NULL, PLAIN_NULL)


def train_rms(cache):
    energy, elements = 0., 0
    for idx in range(len(cache)):
        row = cache[idx]
        edit = row["positive"].double() - row["neutral"].double()
        energy += edit.square().sum().item()
        elements += edit.numel()
    if not elements:
        raise ValueError("Empty training field cache")
    return math.sqrt(energy / elements)


def settings(arm, rms):
    if arm not in ARMS or not math.isfinite(rms) or rms < 1e-4:
        raise ValueError("Expected a declared control and measurable training fields")
    response_scale = 1. if arm in (BASE, NOISE, PLAIN_NULL) else rms
    if arm in (LARGE, LARGE_NULL):
        response_scale = 10.
    physical_noise = .15 if arm in (BASE, HIGH, HIGH_SHUFFLED, LARGE, LARGE_NULL, PLAIN_NULL) else rms
    critic = "permuted-quadratic" if arm in (SHUFFLED, HIGH_SHUFFLED, LARGE_NULL, PLAIN_NULL) else "edit-quadratic"
    return dict(critic=critic, response_scale=response_scale, sigma=physical_noise/response_scale,
                physical_noise=physical_noise, training_edit_rms=rms)


@torch.no_grad()
def check_units(game, cache, recipe):
    """Rebuild two matched initial critics away from the game, preserving its RNG and buffers."""
    active = game.critic
    rms = recipe["training_edit_rms"]
    tau = recipe["physical_noise"]
    if (not math.isclose(game.sigma, recipe["sigma"]) or
        not math.isclose(game.response_scale, recipe["response_scale"]) or
        not math.isclose(active.training_edit_rms.item(), rms, rel_tol=1e-6)):
        raise ValueError("Training options did not reach the native game and critic")
    rows = [cache[i] for i in (0, 9)]
    target, neutral = [torch.cat([r[k] for r in rows]).float().squeeze(2).to(game.device)
                       for k in ("positive", "neutral")]
    noise = torch.randn(target.shape, generator=torch.Generator().manual_seed(8172)).to(target)
    condition = torch.cat([target.flatten(1), neutral.flatten(1)], 1)
    values = []
    comparison_unit = 10. if recipe["response_scale"] == 10. else rms
    for unit in (1., comparison_unit):
        with torch.random.fork_rng(devices=[]):
            critic = EditCoordinateCritic(target.shape[1], unit, mode=recipe["critic"],
                                         edit_rms=rms, sigma=tau/unit).to(game.device)
        critic.load_state_dict(active.state_dict())
        critic.eval()
        real = noise * (tau/unit)
        fake = real + (neutral-target)/unit
        field = torch.stack([target + unit * u for u in (real, fake)])
        logits = torch.stack([critic(u, condition) for u in (real, fake)])
        values.append((field, logits, fake.norm().item()))
    field_error = (values[0][0]-values[1][0]).abs().max().item()
    logit_error = (values[0][1]-values[1][1]).abs().max().item()
    ratio = values[1][2]/values[0][2]
    if max(field_error, logit_error) >= 1e-6 or not math.isclose(ratio, 1/comparison_unit, rel_tol=1e-5):
        raise ValueError(f"Physical candidate/logit equivalence failed: {field_error}, {logit_error}, {ratio}")
    return dict(max_field_abs_error=field_error, max_logit_abs_error=logit_error,
                normalized_to_plain_sample_norm=ratio, comparison_unit=comparison_unit)


class UpdateTrace:
    """Numerical guards and observations on the existing engine forwards and steps."""
    def __init__(self, game):
        self.game = game
        self.samples = []
        self.large = 0
        self.rows = []
        self.critic_hook = game.critic.register_forward_pre_hook(self.capture)
        self.optimizer_hook = game.opt_g.register_step_pre_hook(self.check_gradients)

    def capture(self, critic, inputs):
        if next(critic.parameters()).requires_grad:
            return
        response, condition = (x.detach() for x in inputs[:2])
        if not torch.isfinite(response).all():
            raise FloatingPointError("Nonfinite native generator sample")
        if self.game.completed_steps + 1 in (1, 16, 448):
            self.samples.append((response, condition))

    def check_gradients(self, optimizer, args, kwargs):
        params = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
        self.grad_norm = torch.stack([p.grad.detach().float().norm() for p in params]).norm().item()
        self.large = self.large + 1 if self.grad_norm > 1e4 else 0
        if not math.isfinite(self.grad_norm) or self.large >= 3:
            raise FloatingPointError("Native generator gradient exceeded the response-unit guard")

    def finish(self, metrics):
        tick = self.game.completed_steps
        if not self.samples:
            return
        (fake, condition), (real, _) = self.samples
        self.samples.clear()
        target, neutral = [x.reshape_as(fake) for x in condition.chunk(2, 1)]
        desired = target - neutral
        actual = desired + self.game.response_scale * (fake - real)
        support = desired.abs().sum(1, keepdim=True) > 0
        energy = actual.double().square()
        self.rows.append(dict(tick=tick, g_fake_rms=fake.double().square().mean().sqrt().item(),
                              d_penalty=float(metrics["d_pen"]), g_adv=float(metrics["g_adv"]),
                              generator_gradient_norm=self.grad_norm,
                              training_edit_support_energy=(energy*support).sum().item()/energy.sum().item()
                              if energy.sum().item() > 1e-12 else None))

    def close(self):
        self.critic_hook.remove()
        self.optimizer_hook.remove()
