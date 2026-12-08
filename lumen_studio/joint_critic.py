"""Use the stamped joint encoder on real Anima velocity triplets."""
import torch
from torch import nn

JOINT = "joint"
JOINT_SIGMA = 0.15


def joint_geometry():
    from particle_sliders import winning_formulation

    stamp = winning_formulation()
    return dict(critic="joint-pair-softmin", formulation=stamp.formulation_id,
                critic_width=stamp.spec["critic_width"], hidden_layers=stamp.spec["critic_layers"],
                softmin_temperature=stamp.spec["critic_softmin_temp"],
                per_position=True, condition="target-neutral", spectral_norm="stateless")


class NativeJointCritic(nn.Module):
    """Grade (candidate, target, neutral) once at each native spatial position."""

    def __init__(self, channels, response_scale):
        super().__init__()
        from particle_sliders import winning_formulation

        # The native game supplies raw velocity fields, so the stamp's
        # residual normalization buffers are unused in this host.
        seed_fields = torch.zeros(2, channels, dtype=torch.float32)
        self.joint = winning_formulation().critic(seed_fields, position_dim=channels)
        self.response_scale = response_scale

    def forward(self, response, condition):
        target, neutral = (part.reshape_as(response) for part in condition.chunk(2, dim=1))
        candidate = target + self.response_scale * response
        triplet = torch.cat((candidate, target, neutral), dim=1).movedim(1, -1)
        scores = self.joint.enc(triplet).flatten(1)
        # The native ParticleGAN engine consumes raw logits.
        return self.joint._pool(scores)
