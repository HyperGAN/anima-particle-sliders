"""The phrase review sheet should remain useful when moved away from the run."""

import re
from base64 import b64decode
from io import BytesIO

import pytest
from PIL import Image

from lumen_studio.contracts import atomic_json, file_hash
from lumen_studio.teacher_gallery import write_review_gallery


def test_portable_sheet_keeps_slots_scores_and_images_together(tmp_path):
    def picture(i):
        path = tmp_path / f"{i}.png"
        Image.new("RGB", (640, 480), (i * 40, 30, 100)).save(path)
        return {"path": str(path), "sha256": file_hash(path)}

    def teacher(i):
        return {
            "neutral": "A park",
            "positive": f"{i} <warm> & soft",
            "explicit": f"Cue for scene {i}",
            "neutral_image": picture(i * 2),
            "positive_image": picture(i * 2 + 1),
            "seed": i,
        }

    original, retained, replacement = [teacher(i) for i in range(3)]
    rows = [
        {
            "scene": scene,
            "seed": data["seed"],
            "options": [
                {"positive": data["positive"], "image": data["positive_image"]}
            ],
        }
        for scene, data in zip(
            ("old", "same", "new"), (original, retained, replacement), strict=True
        )
    ]
    path = tmp_path / "teacher-review.json"
    atomic_json(
        path,
        {
            "readings": [
                {"pair": [0, 0], "useful": 0.25},
                {"pair": [2, 0], "useful": 0.75},
            ],
            "selected": [[2, 0], [1, 0]],
        },
    )
    inputs = {
        "vibe": "<script>alert('x')</script>",
        "review_sha256": file_hash(path),
        "record": rows,
        "admitted": {"old": original, "same": retained},
        "kept": {"new": replacement, "same": retained},
    }
    result = write_review_gallery(tmp_path, inputs)
    html = result.read_text()
    assert (
        html.count("Selected for training") == 2 and html.count("Original choice") == 1
    )
    assert (
        html.index("Pair score 0.25")
        < html.index("Pair score 0.75")
        < html.index("No pair check")
    )
    assert "<script" not in html and "2 &lt;warm&gt; &amp; soft" in html
    assert str(tmp_path) not in html and "http:" not in html and "https:" not in html
    assert "Cue for scene 2" in html
    sources = re.findall(r'src="data:image/jpeg;base64,([^"]+)"', html)
    assert len(sources) == 6
    for source, index in zip(sources, (0, 1, 4, 5, 2, 3), strict=True):
        with Image.open(BytesIO(b64decode(source, validate=True))) as image:
            assert image.size == (512, 384)
            assert abs(image.getpixel((0, 0))[0] - index * 40) <= 2

    (tmp_path / "5.png").write_bytes(b"stale")
    with pytest.raises(ValueError, match="image changed"):
        write_review_gallery(tmp_path, inputs)
    assert result.read_text() == html
    atomic_json(path, {})
    with pytest.raises(ValueError, match="review changed"):
        write_review_gallery(tmp_path, inputs)
