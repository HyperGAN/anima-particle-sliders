"""Joint critics on real Anima velocity triplets.

``JOINT2`` is the current winner (stamp ``particle-joint2-r16-v1``): the
core's antisymmetrized, mean-pooled ``JointComparatorCritic`` on a shared-net
rank-16 generator. Anima's slider has no memory channel, so the plain joint2
form applies, not joint-memvis.

``JOINT`` is the retired single-pass soft-min critic (stamp
``particle-joint-1600-v1``). It stays constructible through
``joint_softmin_formulation()`` so studies and FULLs bound to it rebuild the
exact critic they were trained with.
"""
import torch
from torch import nn

JOINT = "joint"
JOINT2 = "joint2"
JOINT_SIGMA = 0.15


def joint_geometry():
    """Recorded geometry of the archived soft-min joint cohort."""
    from particle_sliders.formulation import joint_softmin_formulation

    stamp = joint_softmin_formulation()
    return dict(critic="joint-pair-softmin", formulation=stamp.formulation_id,
                critic_width=stamp.spec["critic_width"], hidden_layers=stamp.spec["critic_layers"],
                softmin_temperature=stamp.spec["critic_softmin_temp"],
                per_position=True, condition="target-neutral", spectral_norm="stateless")


def joint2_geometry():
    """The joint2 winner's transferable native recipe, exactly as the core stamps it."""
    from particle_sliders.joint2 import PLAIN_FORM, geometry

    return geometry(PLAIN_FORM)


def native_joint2_critic(channels):
    """The core's plain joint2 critic over NCHW velocity fields (channel axis 1)."""
    from particle_sliders.joint2 import JointComparatorCritic

    return JointComparatorCritic(channels, channel_axis=1)


class NativeJointCritic(nn.Module):
    """Archived soft-min critic: grade (candidate, target, neutral) once at each native position."""

    def __init__(self, channels, response_scale):
        super().__init__()
        from particle_sliders.formulation import joint_softmin_formulation

        # The native game supplies raw velocity fields, so the stamp's
        # residual normalization buffers are unused in this host.
        seed_fields = torch.zeros(2, channels, dtype=torch.float32)
        self.joint = joint_softmin_formulation().critic(seed_fields, position_dim=channels)
        self.response_scale = response_scale

    def forward(self, response, condition):
        target, neutral = (part.reshape_as(response) for part in condition.chunk(2, dim=1))
        candidate = target + self.response_scale * response
        triplet = torch.cat((candidate, target, neutral), dim=1).movedim(1, -1)
        scores = self.joint.enc(triplet).flatten(1)
        # The native ParticleGAN engine consumes raw logits.
        return self.joint._pool(scores)
