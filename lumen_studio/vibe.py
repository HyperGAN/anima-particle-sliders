"""Anima's opt-in adaptive curation path, separate from catalog configs."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from .contracts import digest
from .jev import concept_rubric
from .study.pair_checks import PAIR_PROTOCOLS, pair_status

SCHEMA = 'anima-vibe-manifest-v1'


class NoQualifyingContexts(ValueError):
    """A finished collection in which no context met the teacher thresholds."""


def workflow_graphs(prompt_model, judge_model, concept):
    """Graphs can be replaced by model-specific saved Nanoodle workflows."""
    question, levels = concept_rubric(concept)
    def link(a, port, b, target):
        return dict(id=a+'-'+b+'-'+target, **{'from': dict(node=a, port=port), 'to': dict(node=b, port=target)})
    prompts = dict(nodes=[
        dict(id='context', type='text', name='Context', fields=dict(text='')),
        dict(id='pairs', type='llm', name='Pairs', fields=dict(model=prompt_model,
            system='You design Anima anime-image training contexts. Read the JSON Context. '
                'Return ONLY a JSON array of exactly count distinct objects with neutral and positive strings. '
                'Each neutral describes an original subject and scene without the requested vibe. '
                'Each positive describes that SAME subject and scene with concrete visible cues for the vibe. '
                'Explore new subjects, scenes and cue combinations. Use history fitness (higher is better) '
                'to learn which contexts work. Keep successful ideas but never repeat a previous prompt pair. '
                'Do not include commentary, scores, named artists, or copyrighted characters.',
            maxTokens=4096, temperature=0.9))], links=[link('context', 'text', 'pairs', 'prompt')])
    scores = dict(nodes=[
        dict(id='criterion', type='text', name='Criterion', fields=dict(text='')),
        dict(id='image', type='upload', name='Image', fields=dict(image='')),
        dict(id='judge', type='decide', name='Score', fields=dict(model=judge_model, mode='score',
            question=question, levels='\n'.join(levels)))],
        links=[link('criterion', 'text', 'judge', 'text'), link('image', 'image', 'judge', 'img1')])
    return prompts, scores


class AnimaVibe:
    def __init__(self, model_dir, workflows, *, device='cuda:0', resolution=512, runtime=None):
        if not device.startswith('cuda:'):
            raise ValueError('vibe rendering and target preparation require CUDA; no CPU model math/offload')
        if type(resolution) is not int or not 512 <= resolution <= 1536 or resolution % 64:
            raise ValueError('resolution must be a multiple of 64 within Anima\'s native 512–1536 range')
        self.model_dir, self.workflows = Path(model_dir).resolve(), workflows
        self.device, self.resolution, self.runtime = device, resolution, runtime
        from .provenance import model_identity
        from .model_profiles import model_profile, sampling
        profile = sampling(runtime) if runtime is not None else model_profile(self.model_dir)
        model = runtime.identity if runtime is not None else model_identity(self.model_dir)
        self.identity = dict(product='anima-particle-sliders', model=model,
            workflows=workflows.identity, resolution=resolution, steps=profile.steps, cfg=profile.cfg,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

    def get_runtime(self):
        if self.runtime is None:
            from .model_profiles import load_runtime
            self.runtime = load_runtime(self.model_dir, device=self.device, verify=True)
        return self.runtime

    def propose(self, *args, **kwargs):
        return self.workflows.propose(*args, **kwargs)

    def score(self, *args, **kwargs):
        return self.workflows.score(*args, **kwargs)

    def render(self, prompt, seed, directory, *, request_id):
        runtime = self.get_runtime()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / 'image.png'
        with runtime.mixer.scales({}):
            runtime.render(prompt, seed, width=self.resolution, height=self.resolution, steps=self.identity["steps"]).save(path)
        return dict(path=str(path), prompt=prompt, seed=seed, request_id=request_id)

    def close(self):
        if self.runtime is not None:
            self.runtime.close()
            self.runtime = None


def neutral_score_limit(identity):
    limit = identity.get('max_neutral_score', 1.0)
    if type(limit) not in (int, float) or not 0 <= limit <= 1:
        raise ValueError('max_neutral_score must be in [0,1]')
    return limit


SCENE_PAIR = "matched-intact-scene-v1"
CALIBRATED_SCENE_PAIR = "matched-calibrated-scene-v2"


def admitted_pair(proof, case, protocol=SCENE_PAIR):
    if protocol == CALIBRATED_SCENE_PAIR and (
            proof.get("neutral_structure") != "pass" or proof.get("positive_structure") != "pass"
            or not isinstance(proof.get("calibration_sha256"), str)
            or not re.fullmatch(r"[a-f0-9]{64}", proof["calibration_sha256"])):
        return False
    return (all(proof.get(side) == case[side]["output"]["sha256"] for side in ("neutral", "positive"))
            and all(type(proof.get(key)) in (int, float) and .8 <= proof[key] <= 1
                    for key in ("neutral_intact", "positive_intact", "matched")))


def free_text_checker(root, vibe, provider, model, retry_pending=False):
    from particle_sliders.candidate_failure import FileRecord
    from .contracts import atomic_json
    from .vibe_calls import CallLedger
    from .vibe_integrity import FrameIntegrity
    from .vibe_observer import observe

    ledger = CallLedger(root, retry_pending=retry_pending)

    class CollectionJudge:
        def _decide(self, images, state, questions):
            inputs = dict(provider=provider, model=model, state=state, questions=questions,
                          images=[im.record.sha256 for im in images])
            return ledger("scene-integrity", inputs, lambda _: observe(provider, model,
                          [im.record.path for im in images], state, questions))["values"]

    detector = FrameIntegrity(root, scene=True)
    detector.judge = CollectionJudge()
    calibration = dict(provider=provider, model=model, **detector.calibrate())
    calibration_sha = digest(calibration)
    atomic_json(Path(root) / "integrity-calibration" / (calibration_sha + ".json"), calibration)
    if not calibration["passed"]:
        raise RuntimeError("Free-text structural detector failed its calibration fixtures")
    state = f'Image 1 is the source and image 2 should show the requested change, “{vibe}”.'
    questions = {key: dict(type="noul", instructions=prompt) for key, prompt in {
        "neutral_intact": "Is image 1 coherent and free of obvious rendering failures?",
        "positive_intact": "Is image 2 coherent and free of accidental splits, duplication or torn forms?",
        "matched": "Does image 2 visibly strengthen the requested effect in the same underlying shot? "
                   "Allow all changes to lighting, style, composition or subjects requested by the phrase."
    }.items()}

    def check(case):
        outputs = {side: case[side]["output"] for side in ("neutral", "positive")}
        pins = {side: output["sha256"] for side, output in outputs.items()}
        inputs = dict(protocol=SCENE_PAIR, provider=provider, model=model, state=state, questions=questions, **pins)
        reply = ledger("scene-pair", inputs, lambda _: observe(provider, model,
                       [v["path"] for v in outputs.values()], state, questions))
        structure = {side + "_structure": detector.check(FileRecord.from_path(Path(ref["path"])))["status"]
                     for side, ref in outputs.items()}
        if "unmeasured" in structure.values():
            raise RuntimeError("Free-text teacher integrity was unmeasured")
        return dict(reply["values"], **pins, **structure, calibration_sha256=calibration_sha)
    check.protocol = CALIBRATED_SCENE_PAIR
    return check


def training_manifest(collection, *, min_score=0.75, check_pair=None, max_neutral_score=None):
    """Only qualified best-of-N contexts become targets; all attempts stay saved."""
    from particle_sliders_vibe import SCHEMA as COLLECTION_SCHEMA, file_digest
    if (collection['identity']['schema'] != COLLECTION_SCHEMA
            or collection['identity']['product'].get('product') != 'anima-particle-sliders'):
        raise ValueError('expected a vibe collection')
    if type(min_score) not in (int, float) or not 0 <= min_score <= 1:
        raise ValueError('min_score must be in [0,1]')
    identity = collection["identity"]
    free_text = "portfolio_round_sha256" not in collection
    if free_text:
        ceiling = identity.get("max_neutral_score", .35) if max_neutral_score is None else max_neutral_score
        identity = dict(identity, pair_check=getattr(check_pair, "protocol", SCENE_PAIR), max_neutral_score=ceiling)
    max_neutral_score = neutral_score_limit(identity)
    variation = 'vibe-' + digest(identity)[:16]
    best = {}
    for round_ in collection['rounds']:
        for candidate in round_['ranking']:
            qualified = [case for case in candidate['cases'] if case['gain'] > 0
                         and case['positive']['judgment']['score'] >= min_score
                         and case['neutral']['judgment']['score'] <= max_neutral_score]
            if not qualified:
                continue
            prompt = candidate['prompt']
            key = tuple(' '.join(prompt[k].casefold().split()) for k in ('neutral', 'positive'))
            for case in sorted(qualified, key=lambda c: -c['gain']):
                if key in best and best[key]['gain'] >= case['gain']:
                    break
                selected = dict(id=digest(dict(round=round_['index'], prompt=prompt)),
                    round=round_['index'], prompt=prompt, seed=case['seed'], fitness=candidate['fitness'],
                    gain=case['gain'], neutral=case['neutral'], positive=case['positive'])
                for side in ('neutral', 'positive'):
                    output = selected[side]['output']
                    if file_digest(output['path']) != output['sha256']:
                        raise ValueError('curated media changed')
                if free_text:
                    proof = check_pair(case) if check_pair else case.get("pair_check")
                    if proof is None:
                        raise ValueError("Free-text teachers require measured integrity and pair decisions")
                    if not admitted_pair(proof, case, identity["pair_check"]):
                        continue
                    selected["pair_check"] = proof
                best[key] = selected
                break
    rows = [dict(id='vibe-' + selected['id'], variation=variation, split='train',
                 neutral=selected['prompt']['neutral'], positive=selected['prompt']['positive'],
                 seeds=[selected['seed']], selection=selected) for selected in best.values()]
    if not rows:
        raise NoQualifyingContexts(
            'no qualifying contexts; continue collection or explicitly change the score threshold')
    manifest = dict(schema=1, extension=SCHEMA, split='train', variation=variation,
        collection_identity=identity, collection_sha256=digest(collection),
        criterion=collection['identity']['vibe'], min_score=min_score, rows=rows)
    manifest['sha256'] = digest(manifest)
    validate_manifest(manifest)
    return manifest


def validate_manifest(manifest):
    """Independent of, and never relaxes, the fixed lighting catalog validator."""
    if manifest.get('extension') != SCHEMA or manifest.get('schema') != 1 or manifest.get('split') != 'train':
        raise ValueError('invalid vibe training manifest')
    if digest({k: v for k, v in manifest.items() if k != 'sha256'}) != manifest.get('sha256'):
        raise ValueError('vibe manifest hash mismatch')
    if not manifest['rows'] or len({r['id'] for r in manifest['rows']}) != len(manifest['rows']):
        raise ValueError('vibe rows must be nonempty and unique')
    if (type(manifest['min_score']) not in (int, float) or not 0 <= manifest['min_score'] <= 1
            or manifest['criterion'] != manifest['collection_identity']['vibe']
            or manifest['variation'] != 'vibe-' + digest(manifest['collection_identity'])[:16]):
        raise ValueError('vibe manifest criterion/identity changed')
    max_neutral_score = neutral_score_limit(manifest['collection_identity'])
    for row in manifest['rows']:
        if (any(not isinstance(row.get(k), str) or not row[k].strip() for k in ('neutral', 'positive'))
                or row['neutral'] == row['positive']):
            raise ValueError('vibe rows require distinct nonempty neutral/positive prompts')
        selected = row['selection']
        protocol = manifest["collection_identity"].get("pair_check")
        if protocol in (SCENE_PAIR, CALIBRATED_SCENE_PAIR):
            if not admitted_pair(selected.get("pair_check", {}), selected, protocol):
                raise ValueError("Free-text teacher pair differs from its integrity and matched-scene evidence")
        elif protocol is not None:
            if protocol != PAIR_PROTOCOLS.get(manifest["criterion"].casefold(), "paired-scene-effect-v1"):
                raise ValueError("Teacher pair protocol differs from the concept")
            check = selected.get("pair_check") or {}
            probability = check.get("separate_boss" if protocol == "separate-boss-v1" else "paired_effect")
            if (check.get("status") != "pass" or pair_status(protocol, probability) != "pass"
                    or any(check.get(side) != selected[side]["output"]["sha256"]
                           for side in ("neutral", "positive"))):
                raise ValueError("Teacher requires a passing paired check on the selected images")
        selected_id = digest(dict(round=selected['round'], prompt=selected['prompt']))
        if (selected.get('id') != selected_id or row['id'] != 'vibe-' + selected_id
                or type(selected['round']) is not int or selected['round'] < 0):
            raise ValueError('vibe row identity changed')
        neutral, positive = (selected[s]['judgment']['score'] for s in ('neutral', 'positive'))
        if any(type(s) not in (int, float) or not 0 <= s <= 1 for s in (neutral, positive)):
            raise ValueError('vibe row scores must be finite and in [0,1]')
        if (row['split'] != 'train' or row['variation'] != manifest['variation']
                or row['neutral'] != selected['prompt']['neutral'] or row['positive'] != selected['prompt']['positive']
                or row['seeds'] != [selected['seed']] or type(selected['seed']) is not int or not 0 <= selected['seed'] < 2**63
                or positive < manifest['min_score'] or positive <= neutral or neutral > max_neutral_score
                or selected['gain'] != positive - neutral):
            raise ValueError('vibe row differs from its qualifying context')


def finished_targets(directory, manifest, model, resolution):
    """Return the index of a complete, intact cache for this exact snapshot, or None."""
    from .contracts import file_hash
    path = Path(directory) / 'index.json'
    if not path.is_file():
        return None
    index = json.loads(path.read_text())
    identity = index['identity']
    expected = {f"{row['id']}-{seed}.pt" for row in manifest['rows'] for seed in row['seeds']}
    if (identity['model'] != model or identity['manifest_sha256'] != manifest['sha256']
            or identity['variation'] != manifest['variation'] or identity['resolution'] != resolution
            or index['input_fingerprint'] != digest(identity)
            or index['fingerprint'] != digest(dict(input=index['input_fingerprint'], shards=index['shards']))
            or {shard['path'] for shard in index['shards']} != expected
            or any(file_hash(Path(directory) / shard['path']) != shard['sha256'] for shard in index['shards'])):
        return None
    return index


def prepare_snapshot(runtime, manifest, directory, *, model, resolution):
    """Prepare a snapshot's frozen targets once.

    A finished cache is returned as saved. Preparing it again would rewrite
    index.json with a new elapsed time and change the file hash that releases pin.
    ``runtime`` is called only when model work remains.
    """
    from .native_targets import prepare_targets
    return finished_targets(directory, manifest, model, resolution) or prepare_targets(
        runtime(), manifest, manifest['variation'], directory, resolution=resolution)


def prepare_main(argv=None):
    """Prepare a frozen cache in Anima's separately pinned native environment."""
    parser = argparse.ArgumentParser(description=prepare_main.__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args(argv)
    if not args.device.startswith('cuda:'):
        parser.error('target preparation requires CUDA')
    manifest = json.loads(args.manifest.read_text())
    validate_manifest(manifest)
    from .provenance import model_identity
    expected = manifest['collection_identity']['product']
    if model_identity(args.model_dir) != expected['model']:
        raise ValueError('target model/runtime differs from the curated model identity')
    loaded = []

    def runtime():
        from .model_profiles import load_runtime
        loaded.append(load_runtime(args.model_dir, device=args.device, verify=True))
        return loaded[0]

    try:
        index = prepare_snapshot(runtime, manifest, args.out, model=expected['model'],
                                 resolution=expected['resolution'])
        print(json.dumps(dict(targets=str(args.out.resolve()), fingerprint=index['fingerprint'])))
    finally:
        for instance in loaded:
            instance.close()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vibe', required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--prompt-model', required=True, help='Nanoodle text-generation model ID')
    parser.add_argument('--judge-model', required=True, help='explicit image-capable decision-model ID')
    parser.add_argument('--judge-provider', choices=('nanogpt', 'typesafe'), default='nanogpt',
                        help='decision API provider (default: nanogpt)')
    parser.add_argument('--prompt-workflow', type=Path, help='override model-specific Context -> Pairs graph')
    parser.add_argument('--score-workflow', type=Path, help='override Criterion + Image -> judge graph')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--rounds', type=int, default=1)
    parser.add_argument('--pool-size', type=int, default=8)
    parser.add_argument('--replace', type=int, default=4)
    parser.add_argument('--best-of', type=int, default=3)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--resolution', type=int, default=512)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--min-score', type=float, default=0.75)
    parser.add_argument('--max-neutral-score', type=float, default=.35)
    parser.add_argument('--prepare-targets', action='store_true')
    parser.add_argument('--retry-pending', action='store_true')
    args = parser.parse_args(argv)
    if not 0 <= args.max_neutral_score <= 1:
        parser.error('--max-neutral-score must be in [0, 1]')
    if not 0 <= args.min_score <= 1:
        parser.error('--min-score must be in [0, 1]')
    try:
        from particle_sliders_vibe import collect, read_json, write_json
        from particle_sliders_vibe.nanoodle import NanoodleWorkflows
    except ImportError as exc:
        raise RuntimeError('install the optional vibe add-on; see VIBE.md') from exc
    prompts, scores = workflow_graphs(args.prompt_model, args.judge_model, args.vibe)
    workflows = NanoodleWorkflows(read_json(args.prompt_workflow) if args.prompt_workflow else prompts,
        read_json(args.score_workflow) if args.score_workflow else scores, judge_provider=args.judge_provider)
    product = AnimaVibe(args.model_dir, workflows, device=args.device, resolution=args.resolution)
    try:
        state = collect(product, vibe=args.vibe, directory=args.out, rounds=args.rounds,
            pool_size=args.pool_size, replace=args.replace, best_of=args.best_of, seed=args.seed,
            retry_pending=args.retry_pending)
        model = next(n["fields"]["model"] for n in workflows.score_graph["nodes"] if n["id"] == workflows.score_node)
        check = free_text_checker(args.out, args.vibe, args.judge_provider, model, args.retry_pending)
        manifest = training_manifest(state, min_score=args.min_score, max_neutral_score=args.max_neutral_score,
                                     check_pair=check)
        # Each snapshot has a fresh immutable manifest/cache identity as collection grows.
        destination = args.out / 'training' / manifest['sha256']
        write_json(destination / 'manifest.json', manifest)
        if args.prepare_targets:
            prepare_snapshot(product.get_runtime, manifest, destination / 'targets',
                             model=product.identity['model'], resolution=args.resolution)
        print(json.dumps(dict(manifest=str(destination / 'manifest.json'),
            targets=str(destination / 'targets') if args.prepare_targets else None,
            qualified_contexts=len(manifest['rows']), selection='raw')))
    finally:
        product.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
