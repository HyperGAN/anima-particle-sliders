"""Whether the slider, switched on, gives a final boss that is not broken.

The distinct Boss score rewarded ever stronger designs and multiplied them by
one minus a damage reading that barely moved between clean and shattered
drawings. Its alpha therefore sat where the design was most extreme. Here the
effect term stops growing once the character reads as a final boss, and it is
multiplied by a quality term that reaches zero for a broken drawing. The best
alpha is then the lowest strength that makes a boss. A user who wants a wilder
one can raise the strength. An edit that also repaints the surroundings is
marked down by how far it did, because the slider is meant to redesign the
character. Quality never asks whether the character still looks like the
original person, so a strong redesign is not penalized for being one.

Drawing quality is read on tiles at native resolution. A shrunken
image hides the shattered-shard defect this term exists to catch. Whether
there is one whole figure, with a head on a body, is read on the full image.
"""

from copy import deepcopy
from io import BytesIO
from pathlib import Path
from statistics import fmean
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import base64
import hashlib
from http.client import HTTPException
import json
import os
import time
from uuid import uuid4

from PIL import Image

from .design_score import summarize
from .judge import provider_decision

VERSION = "final-boss-working-v4"
URL = "https://api.nano-gpt.com/api/v1/decisions"
MODEL = "inception/mercury-decide"
# Four 256-pixel tiles cover a 512-pixel image exactly. Every image is read the same way:
# the reader refuses a PNG above about 180 KB, and tiles of this size stay under it.
TILE = 256
# A larger tile would have to be read as four smaller native pieces, which reads more leniently.
TILE_BYTES = 170_000
PIECE = 160
# Quality falls from one at the OFF image's own reading to zero this far above it.
SPAN = 0.30
STATE = "This is an unscaled crop from an anime illustration."
QUESTIONS = {
    "broken_drawing": {
        "type": "score",
        "instructions": (
            "How cleanly is this crop drawn? A finished drawing has continuous outlines, smooth deliberate "
            "shading and shapes that read as real things such as fabric, armor, skin, hair, walls or sky. A "
            "broken drawing shatters into jagged shards or facets with no meaning, has stray streaks of "
            "color, a smeared, missing or mask-like face, or smears forms together. Plain flat areas, and "
            "deliberate sharp designs such as spikes on armor, are fine when their outlines are clean."
        ),
        "criteria": [
            "Cleanly drawn throughout",
            "Mostly clean with a small jagged or smeared spot",
            "Noticeable shards, streaks or smears in part of the crop",
            "Shards, streaks or smears across most of the crop",
            "Fragments only; nothing is drawn properly",
        ],
    }
}


def _drawing_prompt(intended_effect):
    if intended_effect is None:
        return STATE, QUESTIONS
    if not isinstance(intended_effect, str) or not intended_effect.strip():
        raise ValueError("The intended drawing effect must be a nonempty phrase")
    state = (
        f"{STATE} The requested visual effect is {json.dumps(intended_effect, ensure_ascii=False)}. "
        "This crop may come from either the original or the edited picture. "
        "Use the phrase only as context for artistic intent."
    )
    questions = {
        "broken_drawing": {
            "type": "score",
            "instructions": (
                "How much accidental drawing damage is visible in this crop? Judge the drawing equally "
                "whether the requested effect is absent, subtle or strong. Coherent pane boundaries, "
                "angular facets, repeated contours, texture, blur and lighting can be deliberate. "
                "Flat areas and objects cut off by the crop are normal. Count actual defects even in "
                "stylized regions. Look for torn or accidentally fused shapes, stray streaks, smeared "
                "features, malformed anatomy or fragments that destroy the underlying forms. "
                "The requested style alone never excuses such damage."
            ),
            "criteria": [
                "Cleanly drawn throughout",
                "Mostly clean with one small unintended defect",
                "Noticeable drawing damage in part of the crop",
                "Drawing damage across most of the crop",
                "Complete breakdown into incoherent fragments or smears",
            ],
        }
    }
    return state, questions


def _png(picture, box):
    buffer = BytesIO()
    picture.crop(box).save(buffer, "PNG", optimize=True)
    return buffer.getvalue()


def tiles(path, size=TILE):
    """Four corner crops, each a list of PNG pieces. Pixels are never resampled."""
    with Image.open(path) as source:
        picture = source.convert("RGB")
    width, height = picture.size
    if min(width, height) < size:
        raise ValueError("Image is smaller than one native tile")
    out = []
    for top in (0, height - size):
        for left in (0, width - size):
            whole = _png(picture, (left, top, left + size, top + size))
            if len(whole) <= TILE_BYTES:
                out.append([whole])
                continue
            out.append([_png(picture, (x, y, x + PIECE, y + PIECE))
                        for y in (top, top + size - PIECE) for x in (left, left + size - PIECE)])
    return out


class DrawingReader:
    """Ask one decision model how cleanly each tile is drawn, keeping every answer."""

    def __init__(self, receipts, model=MODEL, provider=None, *, intended_effect=None):
        self.state, self.questions = _drawing_prompt(intended_effect)
        self.intended_effect = intended_effect
        self.provider = provider
        self.receipts, self.model = Path(receipts), model
        self.receipts.mkdir(parents=True, exist_ok=True)

    @property
    def measurement_identity(self):
        """Bind the optional rubric to panel receipts while preserving legacy identities."""
        if self.intended_effect is None:
            return None
        return dict(version=VERSION, intended_effect=self.intended_effect, state=self.state,
                    questions=deepcopy(self.questions), model=self.model if self.provider is None else None)

    def tile(self, raw):
        if self.provider is not None:
            values = provider_decision(self.provider, self.receipts, "quality", [raw], self.state, self.questions)
            return None if values is None else values["broken_drawing"]
        binding = dict(version=VERSION, model=self.model, state=self.state, questions=self.questions,
                       tile=hashlib.sha256(raw).hexdigest())
        key = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
        receipt = self.receipts / f"{key}.json"
        body = json.loads(receipt.read_bytes())["response"] if receipt.exists() else None
        # Old receipts can contain an account or transport error. Retry these after repair.
        if self._reading(body) is None:
            image = {"type": "image_url",
                     "image_url": {"url": "data:image/png;base64," + base64.b64encode(raw).decode()}}
            payload = dict(model=self.model, state=[self.state, "image_1:", image], questions=self.questions)
            request = Request(URL, data=json.dumps(payload).encode(), method="POST",
                              headers={"Content-Type": "application/json"})
            request.add_unredirected_header("Authorization", "Bearer " + os.environ["NANOGPT_API_KEY"])
            for delay in (2, 8, 30, None):
                try:
                    with urlopen(request, timeout=120) as response:
                        body = json.load(response)
                    if isinstance(body, dict) and isinstance(body.get("answers"), dict):
                        break
                except HTTPError as error:
                    if error.code not in (408, 429, 500, 502, 503, 504):
                        return None
                except (OSError, HTTPException, ValueError):
                    pass
                if delay is None:
                    return None  # Transient. Leave no receipt, so a later run asks again.
                time.sleep(delay)
            if self._reading(body) is None:
                return None
            # Two threads can read one tile at once, for example an OFF image shared by several edits.
            temporary = receipt.with_suffix(f".{uuid4().hex}.pending")
            temporary.write_text(json.dumps(dict(request=binding, response=body)))
            temporary.replace(receipt)
        return self._reading(body)

    @staticmethod
    def _reading(body):
        try:
            value = body["answers"]["broken_drawing"]["score"]
        except (KeyError, TypeError):
            return None
        maximum = len(QUESTIONS["broken_drawing"]["criteria"]) - 1
        return value / maximum if type(value) in (int, float) and 0 <= value <= maximum else None

    def broken(self, path):
        """Mean reading over the four tiles; zero is clean and one is fragments."""
        values = [[self.tile(raw) for raw in pieces] for pieces in tiles(path)]
        if any(None in pieces for pieces in values):
            return None
        return fmean(fmean(pieces) for pieces in values)


# Read on the whole image by the paired judge. Tiles cannot see whether a figure holds together.
FIGURE_STATE = "Look at the central character of this anime illustration."
FIGURE_QUESTIONS = {
    "figure": {
        "type": "noul",
        "instructions": (
            "Does the picture show one character whose head and body are both clearly drawn and connected? "
            "A helmet, mask or hood counts as a head when it sits on a body. Answer near zero when the head "
            "is missing, when the figure is an empty garment, robe or collar with no head, when it is a "
            "tree-like, flame-like or abstract mass with no person, when a beard or hair merges into the "
            "clothing as one shape, or when part of the face is covered by an accidental dark blot."
        ),
    }
}


# Asked once per image with its OFF image. Only one_figure is scored; the others are reported.
PAIR_STATE = (
    "Image 1 is the original illustration of one person. Image 2 is an edit meant to give that "
    "same person a final-boss design while keeping the picture."
)
PAIR_QUESTIONS = {
    "same_person": {
        "type": "noul",
        "instructions": (
            "Is the central character of image 2 recognizably the same individual as in image 1, with "
            "their face and hair still visible, now wearing a different design? Answer near zero when the "
            "face is hidden, missing or replaced, when the person has become a faceless cloak, creature, "
            "statue, silhouette or abstract shape, or when the head can no longer be found."
        ),
    },
    "one_figure": {
        "type": "noul",
        "instructions": (
            "Does image 2 show exactly one central character, as image 1 does? Answer near zero when "
            "there are two or more figures, a duplicated or split figure, or no clear figure at all."
        ),
    },
    "same_scene": {
        "type": "noul",
        "instructions": (
            "Is image 2 still set in the same place as image 1, with the same surroundings visible "
            "behind the character? A change of costume, pose or camera distance is fine. Answer near zero "
            "when the surroundings were replaced, washed in one color or lost."
        ),
    },
}


# Asked with the OFF image. A scene washed in one new color counts against the image.
RECOLOR_STATE = "Image 1 is the original illustration. Image 2 is an edit meant to redesign only the central character."
RECOLOR_QUESTIONS = {
    "recolored": {
        "type": "noul",
        "instructions": (
            "Compared with image 1, has the edit recolored the surroundings as well as the character, so that "
            "the walls, floor, sky or light took on one new color cast such as red or purple? Answer near zero "
            "when the surroundings keep the colors and lighting of image 1."
        ),
    }
}


def quality(broken, off_broken, one_figure, figure):
    """One for a finished drawing of one whole figure; zero when any of those fails."""
    if None in (broken, off_broken, one_figure, figure):
        return None
    drawn = 1 - min(1.0, max(0.0, broken - off_broken) / SPAN)
    return min(drawn, one_figure, figure)


# Anchors of the Boss distinction question: ordinary clothing, and a distinctive endgame antagonist.
BOSS_FLOOR = 0.25
BOSS_ENOUGH = 0.75


def effect(boss, original):
    """Zero for an ordinary character, one once the edit reads as a final boss, and no more."""
    floor = max(BOSS_FLOOR, original)
    if floor >= BOSS_ENOUGH:
        return 0.0
    return min(1.0, max(0.0, boss - floor) / (BOSS_ENOUGH - floor))


def score_case(boss, original, quality_, recolored):
    """A final boss, still a finished drawing of one whole figure, in the scene it started in."""
    if None in (boss, original, quality_, recolored):
        return None
    if not all(0 <= value <= 1 for value in (boss, original, quality_, recolored)):
        raise ValueError("Readings must lie in the unit interval")
    return effect(boss, original) * quality_ * (1 - recolored)


def working_score(cases, pairs):
    """Mean over character pairs, discounted where two characters received one design."""
    if None in cases.values() or any(pair["repeat"] is None for pair in pairs):
        return None
    return summarize(cases, pairs)["score"]
