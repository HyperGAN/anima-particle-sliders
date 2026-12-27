"""Bounded teacher replacement and validation-panel construction."""

from concurrent.futures import ThreadPoolExecutor

from particle_sliders.alpha_tune_jev import JEV_MODEL, _Image
from particle_sliders.candidate_failure import FileRecord

from ..contracts import atomic_json, digest, file_hash
from ..vibe import SCHEMA, validate_manifest
from ..vibe_profiles import profile_for
from .judge import provider_identity
from .pair_checks import PAIR_PROTOCOLS
from .outputs import Unmeasured, read


def replacement_scene(scene, concept, index, trial):
    """After five unsuccessful seeds, change the framing on both sides of the pair."""
    if trial < 5:
        return scene
    framing = "Single full-bleed cinematic shot from one camera. The adult subject occupies the foreground in a continuous setting."
    neutral = scene["neutral"].replace(
        "head and shoulders filled by the subject",
        "medium shot with surroundings visible",
    )
    neutral = f"{framing} {neutral}"
    profile = profile_for(concept)
    if profile is not None:
        cues = list(profile.families.values())
        cue = cues[(index + trial) % len(cues)]
        named = (
            f"{concept} screencap"
            if profile.family_choice
            else f"{concept} character reveal"
        )
        treatments = [f"{named}. {neutral} {cue}.", f"{concept}. {cue}. {neutral}"]
    else:
        treatments = [f"{framing} {prompt}" for prompt in scene["treatments"]]
    return dict(neutral=neutral, treatments=treatments, seed=scene["seed"])


def _row(evidence, neutral, option, variation):
    prompt = dict(neutral=neutral, positive=option["prompt"])
    trial = evidence["attempt"] - 1
    key = digest(dict(round=trial, prompt=prompt))
    selection = dict(
        id=key, round=trial, prompt=prompt, seed=evidence["seed"], gain=option["gain"],
        neutral=evidence["neutral"], positive=option["positive"],
    )
    if "pair_check" in option:
        selection["pair_check"] = option["pair_check"]
    return dict(id="vibe-" + key, variation=variation, split="train", **prompt,
                seeds=[evidence["seed"]], selection=selection)


def _manifest(body):
    result = dict(body, sha256=digest(body))
    validate_manifest(result)
    return result


def review_candidates(outputs, vibe, pairs, images, *, collector, admissions_sha256, replay):
    """Run the same strict, ordered OFF/ON review for both native Anima collectors."""
    from particle_sliders_vibe.teacher_review import review_pairs

    provider = getattr(getattr(outputs, "judge", None), "provider", None)
    context = dict(collector=collector, run=digest(str(outputs.root.resolve())),
                   admissions_sha256=admissions_sha256, provider=provider_identity(provider))
    if provider is None:
        context["judge_model"] = JEV_MODEL
    if getattr(outputs, "runtime", None) is not None:
        context["model"] = digest(outputs.runtime.identity)

    def judge(pair, state, questions):
        refs = tuple(_Image.read(FileRecord(**ref)) for ref in images(pair))
        answer = outputs.judge._decide(refs, state, questions)
        return None if answer is None else answer.get("useful")

    selected = review_pairs(outputs.root, vibe=vibe, pairs=pairs, context=context, judge=None if replay else judge)
    if read(outputs.root / "teacher-review.json")["finished_early"]:
        raise ValueError("Anima requires a completed paired review")
    return selected


def _review(outputs, admitted):
    """Review only already qualified alternatives at the original seed of each scene."""
    from particle_sliders_vibe.teacher_review import Pair

    root = outputs.root
    path = root / "manifest.json"
    trials = read(root / "teacher-decisions.json")
    if digest(trials) != admitted["collection_sha256"]:
        raise ValueError("Teacher decisions changed after admission")
    body = {key: value for key, value in admitted.items() if key != "sha256"}
    order, incumbents, contested = [], [], []
    for i, evidence in enumerate(trials):
        eligible = [(j, t) for j, t in enumerate(evidence["treatments"]) if t["eligible"]]
        if not eligible:
            continue
        scene = str(evidence["scene"])
        if scene in order or len(order) == len(admitted["rows"]):
            raise ValueError("Teacher admissions differ from the qualifying scenes")
        original = admitted["rows"][len(order)]
        order.append(scene)
        best, _ = max(eligible, key=lambda item: item[1]["gain"])
        for j, option in eligible:
            row = _row(evidence, original["neutral"], option, admitted["variation"])
            if j == best and row != original:
                raise ValueError("Teacher admission differs from the highest qualifying gain")
            _manifest(dict(body, rows=[row]))  # Includes the original concept-specific pair check.
            for side in ("neutral", "positive"):
                decision = row["selection"][side]
                if decision["integrity"]["status"] != "pass":
                    raise ValueError("Teacher review requires a passing integrity decision")
                FileRecord(**decision["output"]).verify()
            pair = Pair(i, j, scene, option["positive"]["judgment"]["score"], j == best, row)
            if pair.kept:
                incumbents.append(pair)
            if len(eligible) > 1:
                contested.append(pair)
    if len(order) != len(admitted["rows"]):
        raise ValueError("Missing teacher admission evidence")

    def images(pair):
        selection = pair.teacher["selection"]
        return selection["neutral"]["output"], selection["positive"]["output"]

    # Every admitted scene remains represented, including all winners of the final round.
    # With no alternatives, record a zero-question review.
    selected = review_candidates(
        outputs, admitted["criterion"], contested or incumbents, images, collector="anima-vibe-train",
        admissions_sha256=admitted["sha256"],
        replay=path.is_file() or (root / "validation.json").exists() or (root / "frozen").exists(),
    )
    rows = {p.scene: p.teacher for p in incumbents}
    rows.update((p.scene, p.teacher) for p in selected)
    evidence = dict(admissions=admitted["sha256"], review=file_hash(root / "teacher-review.json"))
    result = _manifest(dict(body, rows=[rows[name] for name in order], collection_sha256=digest(evidence)))
    if path.is_file():
        if read(path) != result:
            raise ValueError("Frozen teacher manifest differs from the paired review")
    else:
        atomic_json(path, result)
    return result


def collect(outputs, config, concept, minimum, attempts, *, review_teachers=False):
    root = outputs.root
    identity = dict(
        vibe=concept,
        model=outputs.runtime.identity,
        teacher_config=digest(config),
        effect=outputs.rubric,
        max_neutral_score=config["neutral_ceiling"],
        selection="raw",
        adult_subjects="prompt-only",
        min_score=0.75,
        required=minimum,
    )
    protocol = PAIR_PROTOCOLS.get(concept.casefold())
    if config.get("scene_phrase"):
        protocol = "paired-scene-effect-v1"
    if protocol:
        identity["pair_check"] = protocol
    admissions = root / "teacher-admissions.json"
    if review_teachers:
        from particle_sliders_vibe.teacher_review import POLICY

        identity["teacher_review"] = POLICY
        if admissions.is_file():
            original = read(admissions)
            validate_manifest(original)
            if original["collection_identity"] != identity or len(original["rows"]) < minimum:
                raise ValueError("Teacher admissions belong to another study")
            return _review(outputs, original)
        if (root / "manifest.json").exists() or (root / "teacher-review.json").exists():
            raise ValueError("Missing original admissions for teacher review")
    elif admissions.exists() or (root / "teacher-review.json").exists():
        raise ValueError("Teacher review cannot be disabled on continuation")
    variation = "vibe-" + digest(identity)[:16]
    rows = []
    used = set()
    trials = []
    for trial in range(attempts):
        for index, scene in enumerate(config["teachers"]):
            if index in used:
                continue
            if not config.get("scene_phrase"):
                scene = replacement_scene(scene, concept, index, trial)
            seed = scene["seed"] + 104729 * trial
            neutral = outputs.score(outputs.image(scene["neutral"], seed))
            evidence = dict(
                scene=index,
                attempt=trial + 1,
                seed=seed,
                neutral=neutral,
                treatments=[],
            )
            trials.append(evidence)
            if (
                neutral["integrity"]["status"] == "pass"
                and neutral["judgment"]["score"] is not None
                and neutral["judgment"]["score"] <= config["neutral_ceiling"]
            ):
                with ThreadPoolExecutor(3) as pool:
                    candidates = []
                    for prompt in scene["treatments"]:
                        image = outputs.image(prompt, seed)
                        candidates.append((prompt, pool.submit(outputs.score, image)))
                    for prompt, job in candidates:
                        positive = job.result()
                        score = positive["judgment"]["score"]
                        gain = (
                            score - neutral["judgment"]["score"]
                            if score is not None
                            else None
                        )
                        eligible = (
                            positive["integrity"]["status"] == "pass"
                            and score is not None
                            and score >= 0.75
                            and gain > 0
                        )
                        pair = {}
                        if eligible and protocol:
                            check = outputs.teacher_pair(neutral, positive)
                            pair["pair_check"] = check
                            eligible = check["status"] == "pass"
                        evidence["treatments"].append(
                            dict(
                                prompt=prompt,
                                positive=positive,
                                gain=gain,
                                eligible=eligible,
                                **pair,
                            )
                        )
                qualified = [t for t in evidence["treatments"] if t["eligible"]]
                if qualified:
                    best = max(qualified, key=lambda t: t["gain"])
                    rows.append(_row(evidence, scene["neutral"], best, variation))
                    used.add(index)
            atomic_json(root / "teacher-decisions.json", trials)
        if len(rows) >= minimum:
            break
    if len(rows) < minimum:
        raise Unmeasured(
            f"{len(rows)} of {minimum} required distinct scenes qualified in {attempts} attempts"
        )
    manifest = dict(
        schema=1,
        extension=SCHEMA,
        split="train",
        variation=variation,
        collection_identity=identity,
        collection_sha256=digest(trials),
        criterion=concept,
        min_score=0.75,
        rows=rows,
    )
    manifest = _manifest(manifest)
    if review_teachers:
        atomic_json(admissions, manifest)
        return _review(outputs, manifest)
    atomic_json(root / "manifest.json", manifest)
    return manifest


def validation_panels(outputs, groups, attempts, *, max_neutral=1.):
    path = outputs.root / "validation.json"
    if path.exists():
        panels = read(path)
        if set(panels) != set(groups):
            raise ValueError("The frozen validation groups differ from this study")
        for name, cases in panels.items():
            proposals = {scene["prompt"]: scene["seed"] for scene in groups[name]}
            seen = set()
            if len(cases) < 2:
                raise ValueError(f"Incomplete frozen {name} panel")
            for case in cases:
                prompt, seed = case["prompt"], case["seed"]
                if prompt not in proposals or prompt in seen:
                    raise ValueError(
                        f"Changed or duplicate prompt in frozen {name} panel"
                    )
                offset = seed - proposals[prompt]
                if (
                    offset < 0
                    or offset % 104729
                    or case["off"]["integrity"]["status"] != "pass"
                    or (max_neutral < 1 and case["off"]["judgment"]["score"] > max_neutral)
                ):
                    raise ValueError(f"Invalid matched case in frozen {name} panel")
                seen.add(prompt)
                record = FileRecord(**case["off"]["output"])
                if FileRecord.from_path(record.path) != record:
                    raise ValueError(f"Changed OFF image in frozen {name} panel")
        return panels
    panels = {}
    for group, proposed in groups.items():
        accepted = []
        for scene in proposed:
            for trial in range(attempts):
                seed = scene["seed"] + trial * 104729
                record = outputs.image(scene["prompt"], seed)
                off = outputs.score(record)
                if (
                    off["integrity"]["status"] == "pass"
                    and off["judgment"]["score"] is not None
                    and off["judgment"]["score"] <= max_neutral
                ):
                    accepted.append(dict(prompt=scene["prompt"], seed=seed, off=off))
                    break
        if len(accepted) < 2:
            raise Unmeasured(f"{group} has fewer than two coherent validation scenes")
        panels[group] = accepted
    atomic_json(path, panels)
    return panels
