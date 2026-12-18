"""The header checks copy lumen_studio / core constants; fail here if either drifts (no torch)."""
import ast
import importlib.util
from pathlib import Path

from anima_sampler_fakes import ROOT
from anima_particle_sliders import header


def constants(path):
    """Module-level ``NAME = <literal>`` and ``NAME = dict(<literal kwargs>)`` assignments."""
    found = {}
    for node in ast.parse(Path(path).read_text()).body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        names = ([target.id] if isinstance(target, ast.Name)
                 else [e.id for e in target.elts] if isinstance(target, ast.Tuple) else [])
        values = node.value.elts if isinstance(node.value, ast.Tuple) and len(names) > 1 else [node.value]
        for name, value in zip(names, values):
            try:
                found[name] = ast.literal_eval(value)
            except ValueError:
                if (isinstance(value, ast.Call) and getattr(value.func, "id", None) == "dict"
                        and not value.args):
                    try:
                        found[name] = {k.arg: ast.literal_eval(k.value) for k in value.keywords}
                    except ValueError:
                        pass
    return found


def test_formats_and_models_match_lumen_studio():
    lumen = ROOT / "lumen_studio"
    particles = constants(lumen / "particles.py")
    assert particles["JOINT2_FORMAT"] == header.JOINT2_FORMAT
    assert particles["FORMAT"] == header.ROUTED_FORMAT
    assert particles["V2_FORMAT"] == header.DPERPOS_FORMAT
    assert particles["ARCHITECTURE"]["targets"] == header.TARGETS
    assert constants(lumen / "alpha_adapter.py")["ALPHA_FORMAT"] == header.ROUTED_ALPHA_FORMAT
    merge = constants(lumen / "particle_merge.py")
    assert (merge["FORMAT"], merge["V2_UNION_FORMAT"]) == (header.FITTED_UNION_FORMAT, header.FITTED_V2_UNION_FORMAT)
    noise = constants(lumen / "response_noise.py")
    assert (noise["FORMAT"], noise["SCALAR_FORMAT"]) == (header.CAPTION_FIELD_FORMAT, header.CAPTION_SCALAR_FORMAT)
    single = constants(ROOT / "single_particle.py")
    assert (single["ORIGINAL_FORMAT"], single["ALPHA_FORMAT"]) == (header.SINGLE_FORMAT, header.SINGLE_ALPHA_FORMAT)
    profiles = constants(lumen / "model_profiles.py")
    assert (profiles["TURBO_MODEL"], profiles["REGULAR_MODEL"]) == (header.TURBO_MODEL, header.REGULAR_MODEL)


def test_joint2_architecture_matches_the_core_winner():
    spec = importlib.util.find_spec("particle_sliders")
    joint2 = constants(Path(next(iter(spec.submodule_search_locations))) / "joint2.py")
    routed = constants(ROOT / "lumen_studio" / "particles.py")["ARCHITECTURE"]
    # particles.JOINT2_ARCHITECTURE = dict(ARCHITECTURE, rank=..., ...) minus branch_width
    expected = dict(routed, rank=joint2["RANK"], particles=joint2["PARTICLES"],
                    particle_dim=joint2["PARTICLE_DIM"], router_width=joint2["ROUTER_WIDTH"],
                    alpha=joint2["ALPHA"], generator=joint2["GENERATOR"], net_width=joint2["NET_WIDTH"],
                    shared_net=True, formulation=joint2["PROFILE"])
    del expected["branch_width"]
    assert header.JOINT2_ARCHITECTURE == expected
    assert header.JOINT2_PROFILE == joint2["PROFILE"] == "particle-joint2-r16-v1"
    source = (ROOT / "lumen_studio" / "particles.py").read_text()
    assert 'del JOINT2_ARCHITECTURE["branch_width"]' in source and "shared_net=True" in source
