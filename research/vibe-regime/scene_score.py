"""Measure a phrase on the same scale on OFF and ON, with independent image and pair checks."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import os
from pathlib import Path
from statistics import fmean

from particle_sliders.alpha_tune_jev import _Image
from particle_sliders.candidate_failure import FileRecord

from lumen_studio.study import working_score as ws
from lumen_studio.vibe_integrity import complete_ambiguity
from lumen_studio.study import directional_edits as edits
import teacher_checks
from teacher_selection import MAX_NEUTRAL_SCORE, MIN_QUALITY, eligible_for_checks


class SceneReader:
    teaching_profile = None

    def __init__(self, outputs, questions, *, rewrite_off=None):
        self.out, self.questions = outputs, questions
        self.rewrite_off = rewrite_off
        self.frozen_cases = None
        self.directional = "direction" in questions.get("pair", {}).get("questions", {})

    def for_teaching(self, profile):
        """Keep the dedicated teacher rubric out of strength search and evaluation."""
        reader = SceneReader(self.out, dict(self.questions, effect=teacher_checks.effect_question(profile)))
        reader.teaching_profile = profile
        return reader

    def answers(self, images, key):
        question = self.questions[key]
        return self.out.judge._decide(images, question["state"], question["questions"]) or {}

    def single(self, ref):
        record = FileRecord.from_path(Path(ref["path"]))
        if record.sha256 != ref["sha256"]:
            raise ValueError("Rendered image changed before scoring")
        picture = _Image.read(record)
        integrity = self.out.integrity.check(record)
        status = integrity["status"]
        if complete_ambiguity(integrity):
            # The judge answered every defect question, but did not establish an intact image.
            status = "ambiguous"
        answer = self.answers((picture,), "effect")
        result = dict(effect=answer.get("effect"), broken=self.out.drawing.broken(record.path), structure=status)
        if self.directional:
            result["headroom"] = answer.get("headroom")
        return result

    def measure(self, off, on, baseline):
        candidate = self.single(on)
        pair = tuple(_Image.read(FileRecord(**r)) for r in (off, on))
        answer = self.answers(pair, "pair")
        matched = answer.get("matched")
        before, after = baseline["effect"], candidate["effect"]
        broken, off_broken = candidate["broken"], baseline["broken"]
        quality = case = None
        if None not in (broken, off_broken, matched):
            damage = max(0, broken - off_broken) / ws.SPAN
            quality = min(1 - broken, 1 - off_broken, max(0, 1 - damage), matched)
        statuses = (baseline["structure"], candidate["structure"])
        if any(status in ("fail", "ambiguous") for status in statuses):
            case = 0.
        elif statuses == ("pass", "pass") and None not in (before, after, quality):
            case = ws.effect(after, before) * quality
        result = dict(on=on, original=before, boss=after, broken=broken, off_broken=off_broken,
                      baseline_structure=statuses[0], candidate_structure=statuses[1], matched=matched,
                      quality=quality, case=case)
        if self.directional:
            direction = answer.get("direction")
            result.update(direction=direction, headroom=baseline.get("headroom"))
            if not edits.valid(direction) or not edits.valid(result["headroom"]):
                result["case"] = None
            elif case is not None and not edits.improves(before, after, direction):
                result["case"] = 0.
        if self.teaching_profile and eligible_for_checks(result, profile=self.teaching_profile):
            result["checks"] = self.out.judge._decide(
                pair, teacher_checks.PAIR_STATE, teacher_checks.questions(self.teaching_profile)
            )
        return result

    def baseline_cases(self, scenes):
        if self.frozen_cases is not None:
            cases = {scene["id"]: self.frozen_cases[scene["id"]] for scene in scenes}
            for case in cases.values():
                if FileRecord.from_path(Path(case["off"]["path"])).sha256 != case["off"]["sha256"]:
                    raise ValueError("Frozen comparison baseline changed")
            return cases
        attempts = int(os.environ.get("ANIMA_REGIME_BASELINE_SEEDS", 4))
        if attempts < 1:
            raise ValueError("The OFF baseline seed budget must be positive")
        rewrites = int(os.environ.get("ANIMA_REGIME_BASELINE_REWRITES", 4)) if self.rewrite_off else 0
        if rewrites < 0:
            raise ValueError("The OFF baseline rewrite budget must be nonnegative")
        return {scene["id"]: self.baseline_case(scene, attempts, rewrites) for scene in scenes}

    def baseline_case(self, scene, attempts, rewrites):
        prompt = scene["neutral"]
        rejected = []
        for variant in range(rewrites + 1):
            for attempt in range(attempts):
                seed = scene["seed"] + attempt * 104729
                off = asdict(self.out.image(prompt, seed))
                baseline = self.single(off)
                if None in baseline.values() or baseline["structure"] == "unmeasured":
                    raise RuntimeError(f"Unmeasured OFF baseline for {scene['id']}; resume to retry")
                suitable = (edits.control(baseline["effect"], baseline.get("headroom"), MAX_NEUTRAL_SCORE)
                            if self.directional else baseline["effect"] <= MAX_NEUTRAL_SCORE)
                if (suitable and baseline["structure"] == "pass"
                        and 1 - baseline["broken"] >= MIN_QUALITY):
                    return dict(prompt=prompt, seed=seed, off=off, baseline=baseline, framing=scene["framing"])
            rejected.append(prompt)
            if variant < rewrites:
                prompt = self.rewrite_off(scene, rejected)
        if rewrites:
            raise RuntimeError(f"No intact, vibe-clean OFF baseline for {scene['id']} after {rewrites} rewrites "
                               f"with {attempts} seeds per prompt; resume with a larger OFF baseline budget")
        raise RuntimeError(f"No intact, vibe-clean OFF baseline for {scene['id']} in {attempts} seeds; "
                           "raise ANIMA_REGIME_BASELINE_SEEDS to continue the same seed sequence")

    def panel(self, pool: ThreadPoolExecutor, cases, on, *, confirmation=False, previous=None):
        rows = dict(previous) if previous is not None else {}
        for _ in range(4):
            jobs = {c: pool.submit(self.measure, case["off"], on[c], case["baseline"])
                    for c, case in cases.items() if c not in rows or rows[c]["case"] is None}
            rows.update({c: job.result() for c, job in jobs.items()})
            if all(row["case"] is not None for row in rows.values()):
                break
        values = [row["case"] for row in rows.values()]
        score = fmean(values) if None not in values else None
        working = sum(row["case"] is not None and row["case"] > 0 and row["quality"] >= MIN_QUALITY
                      and ws.effect(row["boss"], row["original"]) >= .5 for row in rows.values())
        required = max(1, (len(cases) + 1) // 2) if confirmation else 1
        structures = {row["candidate_structure"] for row in rows.values()}
        status = ("fail" if "fail" in structures else "unmeasured" if score is None or structures != {"pass"}
                  else "pass" if working >= required else "fail")
        return dict(status=status, score=score, working=working, required_working=required, rows=rows)
