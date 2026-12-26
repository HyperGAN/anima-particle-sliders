"""Merge the current Anima Joint2 exports without fitting another generator."""

from .exact_merge import canonical, cohort, require_joint2


def merge(request):
    from particle_io import ParticleNetwork
    from particle_slider_merging.union import write_union

    if request.get("options"):
        raise ValueError("Exact Anima merging does not use calibration options")

    def validate(path, model):
        require_joint2(path)
        network, metadata = ParticleNetwork.load(path)
        return cohort(model, network, metadata["model_identity"])

    return write_union({**request, "model": canonical(request["model"])}, validate=validate)
