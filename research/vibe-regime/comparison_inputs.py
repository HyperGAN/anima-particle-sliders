"""Freeze admitted teachers, targets and evaluation cases for a Studio comparison."""
import errno
import fcntl
import os
import shutil
import tempfile
from pathlib import Path

from lumen_studio.contracts import atomic_json, digest, file_hash
from lumen_studio.study.outputs import read
from comparison_input_versions import previous_materializer

FILES = ("spec.json", "teachers.json", "targets/index.json", "comparison-panels.json",
         "training-model.json", "decision-provider.json", "scene-questions.json")
PHRASE = "Bad Intent"


def catalog_spec(product):
    splits = {}
    for split in ("train", "dev"):
        manifest = read(product / "data" / f"bad-intent-{split}.json")
        if manifest["split"] != split or manifest["variation"] != "uncanny":
            raise ValueError("Expected the Bad Intent uncanny manifests")
        splits[split] = manifest["rows"]

    def scene(row, seed):
        return dict(id=f"{row['id']}-{seed}", seed=seed, neutral=row["neutral"],
                    framing=row["shared"]["framing"])

    # Try one seed per row before revisiting a prompt. Admission uses the app's
    # normal visual checks. The catalog supplies one treatment per neutral.
    teaching = [dict(scene(row, row["seeds"][i]), treatments=[dict(positive=row["positive"])])
                for i in range(max(len(row["seeds"]) for row in splits["train"]))
                for row in splits["train"] if i < len(row["seeds"])]
    heldout = [scene(row, row["seeds"][0]) for row in splits["dev"]]
    if len(heldout) < 4:
        raise ValueError("The comparison needs four disjoint held-out panels")
    groups = ("watched", "search", "confirmation", "ranking")
    return dict(vibe=PHRASE, catalog="uncanny", teaching=teaching,
                **{group: heldout[i::len(groups)] for i, group in enumerate(groups)})


def shared_inputs(parent, binding, prepare):
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # A materialization-only change can read a completed input set produced by the older code.
    # Every other binding field, including the trainer, model, provider and prompt, must match.
    if previous := previous_materializer(binding.get("panels")):
        prior_binding = dict(binding, panels=previous)
        prior = parent / digest(prior_binding)
        if (prior / "prepare.lock").exists():
            with (prior / "prepare.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_SH)
                if (prior / "prepared.json").is_file():
                    saved = read(prior / "prepared.json")
                    if saved != dict(binding=prior_binding, files={f: file_hash(prior / f) for f in FILES}):
                        raise ValueError("Frozen comparison inputs differ from their original receipt")
                    return prior, digest(saved)
    directory = parent / digest(binding)
    directory.mkdir(mode=0o700, exist_ok=True)
    with (directory / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt = directory / "prepared.json"
        if not receipt.exists():
            prepare(directory)
            atomic_json(receipt, dict(binding=binding, files={f: file_hash(directory / f) for f in FILES}))
        saved = read(receipt)
        if saved != dict(binding=binding, files={f: file_hash(directory / f) for f in FILES}):
            raise ValueError("Frozen comparison inputs differ from their preparation receipt")
    return directory, digest(saved)


def bind_inputs(root, directory, identity, architecture):
    marker = root / "comparison.json"
    binding = dict(inputs_sha256=identity, architecture=architecture, inputs=str(directory))
    if marker.exists() and read(marker) != binding:
        raise ValueError("This run is already bound to different comparison inputs or architecture")
    atomic_json(marker, binding)
    for name in ("spec.json", "teachers.json"):
        source = read(directory / name)
        if (root / name).exists() and read(root / name) != source:
            raise ValueError("Saved comparison inputs differ: " + name)
        atomic_json(root / name, source)
    targets = root / "targets"
    if not targets.exists():
        targets.symlink_to(directory / "targets", target_is_directory=True)
    elif file_hash(targets / "index.json") != file_hash(directory / "targets/index.json"):
        raise ValueError("Saved comparison target index differs")
    for receipt in (directory / "images").glob("*/render.json"):
        render = read(receipt)
        image = receipt.with_name("image.png")
        if render["image"]["path"] != str(image) or file_hash(image) != render["image"]["sha256"]:
            raise ValueError("Comparison render differs from its receipt")
        dest = root / "images" / image.parent.name
        dest.mkdir(parents=True, exist_ok=True)
        local = dest / image.name
        if not local.exists():
            try:
                os.link(image, local)
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
                # The shared teacher cache and Studio's run storage can be on different volumes.
                with tempfile.NamedTemporaryFile(dir=dest, delete=False) as stream:
                    tmp = Path(stream.name)
                try:
                    shutil.copyfile(image, tmp)
                    if file_hash(tmp) != render["image"]["sha256"]:
                        raise ValueError("Copied comparison render differs from its receipt")
                    os.replace(tmp, local)
                finally:
                    tmp.unlink(missing_ok=True)
        elif file_hash(local) != render["image"]["sha256"]:
            raise ValueError("Job render differs from shared inputs")
        atomic_json(dest / receipt.name, dict(render, image=dict(render["image"], path=str(local))))
    return read(directory / "comparison-panels.json")
