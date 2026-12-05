"""Ask the configured NanoGPT model to review one completed experimental cycle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import requests


def prompt_for(brief, evidence, question):
    return (brief.rstrip() + "\n\nCompleted cycle evidence (JSON)\n" +
            json.dumps(evidence, indent=2, ensure_ascii=False) +
            "\n\nCurrent decision\n" + question.strip() +
            "\nGive the recommendation first. Distinguish measured findings, hypotheses and selection rules. "
            "Name the control and the condition for stopping or advancing. Respond in at most 500 words.")


def review(prompt, directory):
    from fcntl import flock, LOCK_EX
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (directory / "review.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        return _review(prompt, directory)


def _review(prompt, directory):
    model = "google/gemini-4-neon"
    encoded = prompt.encode("utf-8")
    fingerprint = hashlib.sha256(encoded).hexdigest()
    receipt = directory / "receipt.json"
    answer = directory / "answer.md"
    if receipt.is_file():
        saved = json.loads(receipt.read_text())
        if saved["question_sha256"] != fingerprint or saved["model"] != model:
            raise ValueError("This cycle directory already contains a different review")
        if saved["answer_sha256"] != hashlib.sha256(answer.read_bytes()).hexdigest():
            raise ValueError("The saved response changed")
        return saved
    key = os.environ.get("NANOGPT_API_KEY")
    if not key and os.environ.get("CREDENTIALS_DIRECTORY"):
        key = (Path(os.environ["CREDENTIALS_DIRECTORY"]) / "nanogpt").read_text().strip()
    if not key:
        raise ValueError("Configure the NanoGPT API key for this review")
    (directory / "question.txt").write_bytes(encoded)
    body = dict(model=model, stream=True, reasoning_effort="low", max_tokens=12000,
                messages=[dict(role="user", content=prompt)])
    meta = dict(model=model, question_sha256=fingerprint)
    with requests.post("https://api.nano-gpt.com/api/v1/chat/completions", json=body,
                       headers={"Authorization": "Bearer " + key}, stream=True, allow_redirects=False,
                       timeout=(15,420)) as response:
        if response.status_code != 200:
            raise RuntimeError(f"NanoGPT returned HTTP {response.status_code}")
        chunks = []
        for line in response.iter_lines():
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            item = json.loads(data)
            if item.get("error"):
                raise RuntimeError("NanoGPT reported an incomplete model response")
            if item.get("id"):
                meta["request_id"] = item["id"]
            if item.get("model"):
                meta["reported_model"] = item["model"]
            for choice in item.get("choices", []):
                value = (choice.get("delta") or {}).get("content")
                if isinstance(value,str):
                    chunks.append(value)
                elif isinstance(value,list):
                    chunks.extend(part["text"] for part in value if isinstance(part,dict)
                                  and part.get("type") in ("text","output_text") and isinstance(part.get("text"),str))
                if choice.get("finish_reason"):
                    meta["finish_reason"] = choice["finish_reason"]
    text = "".join(chunks).strip()
    if not text or meta.get("finish_reason") != "stop" or meta.get("reported_model") != model:
        raise ValueError("No complete, attributable Google Neon response")
    answer.write_text(text+"\n")
    meta["answer_sha256"] = hashlib.sha256(answer.read_bytes()).hexdigest()
    with tempfile.NamedTemporaryFile(dir=directory,mode="w",delete=False) as stream:
        json.dump(meta,stream,indent=2)
        stream.write("\n")
    Path(stream.name).replace(receipt)
    return meta


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("brief","evidence","question","output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args=parser.parse_args()
    prompt=prompt_for(args.brief.read_text(),json.loads(args.evidence.read_text()),args.question.read_text())
    print(json.dumps(review(prompt,args.output)))
