"""Portable review sheet for the written-scene phrase trainer."""

import base64
import json
import os
from functools import cache
from html import escape
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from .contracts import file_hash

_STYLE = """
*{box-sizing:border-box}
body{margin:auto;max-width:66rem;padding:clamp(1rem,4vw,3rem);color:#182327;
background:#f6f7f4;font:1rem/1.5 system-ui,sans-serif;overflow-wrap:anywhere}
h1,h2,p,figure{margin:0}h1{line-height:1.18;font-size:clamp(1.35rem,3.3vw,2.1rem);text-wrap:balance}
h2{font-size:1.1rem}header p{margin:.75rem 0}small{color:#4b6066}
.stats{display:flex;gap:1.4rem;flex-wrap:wrap;margin:.7rem 0}
.stats b{font-size:1.3rem;display:block}section{border-top:1px solid #b9c7c3;padding:1rem 0}
header details{margin-bottom:1rem;color:#30454b}header summary{font-weight:bold}
.grid,.images{display:grid;gap:1rem;grid-template-columns:repeat(2,minmax(0,1fr))}
.grid{margin:1rem 0}.images{gap:.45rem;margin-top:.6rem}
article{background:white;border:1px solid #cbd4d0;border-radius:.6rem;padding:.8rem}
article>p{font-variant-numeric:tabular-nums;float:right;font-size:.92rem}
.selected{border:2px solid #176453}.selected b{color:#145545}
img{display:block;width:100%;height:auto;border-radius:.25rem}figcaption{font-weight:600}
details{margin-top:.5rem}summary{cursor:pointer}details p{margin:.5rem 0;font-size:.9rem}
@media(max-width:700px){.grid{grid-template-columns:minmax(0,1fr);margin:.5rem 0;gap:.65rem}
article{padding:.55rem}section{padding:.6rem 0}header details{margin-bottom:.7rem}}
@media(max-width:359px){article>p{float:none}.stats{font-size:.9rem;gap:1rem}}
"""


def write_review_gallery(root, teachers):
    """Show each actual training pair and the original it displaced, without remote assets."""
    from PIL import Image

    root = Path(root)
    path = root / "teacher-review.json"
    if file_hash(path) != teachers["review_sha256"]:
        raise ValueError("Teacher review changed before gallery creation")
    review = json.loads(path.read_bytes())
    scores = {tuple(r["pair"]): r["useful"] for r in review["readings"]}
    # The reviewer returns replacements in the original admission slots. Both
    # mappings retain that order in the final teachers.json.
    slots = list(
        zip(teachers["admitted"].items(), teachers["kept"].items(), strict=True)
    )
    changed = [(old, new) for old, new in slots if old != new]
    unchanged = [(old, new) for old, new in slots if old == new]
    index = {}
    for i, row in enumerate(teachers["record"]):
        for j, option in enumerate(row["options"]):
            index[
                (
                    row["scene"],
                    row["seed"],
                    option["positive"],
                    option["image"]["sha256"],
                )
            ] = (i, j)

    @cache
    def thumb(filename, sha256):
        if file_hash(filename) != sha256:
            raise ValueError("Teacher image changed before gallery creation")
        with Image.open(filename) as image:
            image.thumbnail((512, 512), Image.Resampling.LANCZOS)
            payload = BytesIO()
            image.convert("RGB").save(payload, format="JPEG", quality=90)
        return base64.b64encode(payload.getvalue()).decode("ascii")

    def card(pair, label, selected):
        scene, teacher = pair
        position = index[
            (
                scene,
                teacher["seed"],
                teacher["positive"],
                teacher["positive_image"]["sha256"],
            )
        ]
        score = scores.get(position)
        reading = "No pair check needed" if score is None else f"Pair score {score}"
        css = ' class="selected"' if selected else ""
        text = [
            f'<article{css}><b>{label}</b><p>{escape(reading)}</p><div class="images">'
        ]
        for which, caption in (("neutral", "OFF"), ("positive", "ON")):
            ref = teacher[which + "_image"]
            data = thumb(ref["path"], ref["sha256"])
            text.append(
                f'<figure><img loading="lazy" alt="{caption}" src="data:image/jpeg;base64,{data}">'
                f"<figcaption>{caption}</figcaption></figure>"
            )
        text.append(
            f"</div><small>{escape(str(scene))} · Seed {int(teacher['seed'])}</small>"
            "<details><summary>Prompts</summary>"
        )
        for key, name in (
            ("neutral", "Original"),
            ("positive", "Edit"),
            ("explicit", "Explicit cue"),
        ):
            if key in teacher:
                text.append(
                    f"<p><strong>{name}</strong> {escape(str(teacher[key]))}</p>"
                )
        return "".join(text) + "</details></article>"

    page = [
        (
            '<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>Anima teacher review</title><style>{_STYLE}</style><main><header>"
            "<small>ANIMA / TEACHER REVIEW</small>"
            f'<h1>{escape(teachers["vibe"])}</h1><div class="stats">'
            f"<span><b>{len(slots)}</b>selected</span><span><b>{len(changed)}</b>replaced</span>"
            f"<span><b>{len(scores)}</b>pairs checked</span></div>"
            "<details><summary>How are replacements chosen?</summary>"
            "<p>Each OFF and ON pair shares a seed. Review checks whether the edit clearly adds "
            "the requested effect while preserving the subject and shot.</p>"
            "<p>A replacement needs a score of at least 0.75 and an original at or below 0.25. "
            "Scores describe training examples. Slider quality is measured separately.</p></details></header>"
        )
    ]
    for number, (old, new) in enumerate(changed + unchanged, 1):
        status = "Replaced" if old != new else "Kept"
        page.append(f'<section><h2>{number:02d} · {status}</h2><div class="grid">')
        if old != new:
            page.append(card(old, "Original choice", False))
        page.append(card(new, "Selected for training", True))
        page.append("</div></section>")
    page.append("</main></html>")
    result = root / "teachers.html"
    with NamedTemporaryFile("w", dir=root, encoding="utf-8", delete=False) as f:
        f.write("\n".join(page))
    os.replace(f.name, result)
    return result
