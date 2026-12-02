"""Read exact legacy observations and reserve the A1 follow-up allowance before each new Jev call."""

from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING
from hashlib import sha256
import fcntl
import json
import os
from pathlib import Path
import re
import sqlite3
from urllib.request import urlopen

from particle_sliders import alpha_tune_jev as jev
from lumen_studio.contracts import atomic_json

CATALOG = "https://api.nano-gpt.com/api/v1/decision-models"
MAX_NANODOLLARS = 5_000_000_000
MAX_ATTEMPTS = 22_000
EXPECTED_REVISION = "typesafe/jev-1.14-20261014"
STOCK_DECIDE = jev.JevJudge._decide


def utc():
    return datetime.now(timezone.utc).isoformat()


def db(root):
    conn = sqlite3.connect(root / "budget.sqlite", timeout=60, isolation_level=None)
    conn.row_factory = sqlite3.Row
    return conn


def init(root):
    root.mkdir(parents=True, exist_ok=True)
    with closing(db(root)) as conn:
        conn.executescript("""
          CREATE TABLE IF NOT EXISTS cache (key TEXT, path TEXT, PRIMARY KEY(key,path));
          CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, unit TEXT, started TEXT,
            reserved INTEGER, liability INTEGER, status TEXT, usage TEXT, revision TEXT, settled TEXT);
        """)


def index(root, volumes):
    """Record filenames only. Request and response are verified when read."""
    skip = {
        ".git",
        "__pycache__",
        "site-packages",
        ".venv",
        "uv-cache",
        "env",
        "venv",
        "node_modules",
        "samples",
        "model",
    }
    names = re.compile(r"([0-9a-f]{64})\.(?:json|pending)$")
    with closing(db(root)) as conn:
        for volume in volumes:
            for project in sorted(volume.glob("*anima*")):
                for wd, folders, files in os.walk(project):
                    folders[:] = [x for x in folders if x not in skip]
                    entries = [
                        (m[1], str(Path(wd) / f))
                        for f in files
                        if (m := names.fullmatch(f))
                    ]
                    if entries:
                        conn.execute("BEGIN")
                        conn.executemany(
                            "INSERT OR IGNORE INTO cache VALUES (?,?)", entries
                        )
                        conn.commit()


def read_tariff(root):
    # A public metadata request. The input price and model capability are checked before billing.
    with urlopen(CATALOG, timeout=25) as response:
        raw = response.read()
    model = next(r for r in json.loads(raw)["data"] if r["id"] == jev.JEV_MODEL)
    price = model["pricing"]
    max_tokens = model["decision_input"]["image_limits"]["maxPromptTokens"]
    if (
        price["unit"] != "per_million_tokens"
        or price["currency"] != "USD"
        or Decimal(str(price["prompt"])) != Decimal(".042")
        or price["completion"] != 0
        or "image" not in model["architecture"]["input_modalities"]
        or not 0 < max_tokens <= 262144
    ):
        raise ValueError(
            "Jev tariff or image context no longer matches the A1 allocation"
        )
    atomic_json(
        root / "live-tariff.json",
        dict(
            at=utc(),
            source=CATALOG,
            catalog_sha256=sha256(raw).hexdigest(),
            selected_model=model,
        ),
    )
    return Decimal(str(price["prompt"])), max_tokens


class JevTranche:
    def __init__(self, root, unit):
        self.root, self.unit = root, unit
        init(root)
        self.price, self.max_tokens = read_tariff(root)
        self.reservation = int(
            (self.price * self.max_tokens * 1000).to_integral_value(
                rounding=ROUND_CEILING
            )
        )
        self.directory = root / "judgments"

    def _read(self, path, binding, questions):
        data = json.loads(path.read_bytes())
        if data.get("request") != binding or data.get("status") != "ok":
            return None
        if jev._digest(data["response"]) != data["response_sha256"]:
            raise ValueError("Changed exact Jev receipt")
        if data["response"].get("model") != EXPECTED_REVISION:
            return None
        return jev._response_values(data["response"], questions)

    def decide(self, images, state, questions):
        binding = dict(
            endpoint=jev.JEV_URL,
            model=jev.JEV_MODEL,
            state=state,
            questions=questions,
            images=[im.identity() for im in images],
        )
        key = jev._digest(binding)
        locks = self.root / "request-locks"
        locks.mkdir(exist_ok=True)
        with (locks / key).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return self._decide_locked(images, state, questions, binding, key)

    def _decide_locked(self, images, state, questions, binding, key):
        path = self.directory / (key + ".json")
        with closing(db(self.root)) as conn:
            candidate_paths = [
                Path(r[0])
                for r in conn.execute(
                    "SELECT path FROM cache WHERE key=? ORDER BY path", (key,)
                )
            ]
            for candidate in [path, *candidate_paths]:
                if (
                    candidate.suffix == ".json"
                    and candidate.is_file()
                    and (reading := self._read(candidate, binding, questions))
                    is not None
                ):
                    return reading
            for candidate in candidate_paths:
                if candidate.suffix == ".pending" and candidate.is_file():
                    if (
                        json.loads(candidate.read_bytes()) == binding
                        and not candidate.with_suffix(".json").exists()
                    ):
                        return None
            if not os.environ.get("NANOGPT_API_KEY"):
                raise RuntimeError("No configured credential for a new Jev request")
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT 1 FROM calls WHERE key=?", (key,)).fetchone():
                conn.rollback()
                return None
            count, liability = conn.execute(
                "SELECT count(*),coalesce(sum(liability),0) FROM calls"
            ).fetchone()
            if count >= MAX_ATTEMPTS or liability + self.reservation > MAX_NANODOLLARS:
                raise RuntimeError("A1 Jev allocation exhausted")
            conn.execute(
                "INSERT INTO calls VALUES (?,?,?,?,?,?,NULL,NULL,NULL)",
                (key, self.unit, utc(), self.reservation, self.reservation, "reserved"),
            )
            conn.commit()
        # A crash or ambiguous response keeps the full reservation. The request is never retried.
        STOCK_DECIDE(
            jev.JevJudge(self.directory, "A1 follow-up"), images, state, questions
        )
        if not path.is_file():
            return None
        data = json.loads(path.read_bytes())
        if (
            data.get("request") != binding
            or jev._digest(data["response"]) != data["response_sha256"]
        ):
            raise ValueError("New Jev response does not match its reservation")
        response = data["response"]
        usage = response.get("usage", {})
        liability = self.reservation
        if "input_tokens" in usage and "estimated_cost" in usage:
            estimated = Decimal(str(usage["estimated_cost"])) * 10**9
            token_cost = Decimal(str(usage["input_tokens"])) * self.price * 1000
            liability = int(
                max(estimated, token_cost).to_integral_value(rounding=ROUND_CEILING)
            )
            if not 0 <= liability <= self.reservation:
                raise RuntimeError("Provider usage exceeds the advertised ceiling")
        with closing(db(self.root)) as conn:
            conn.execute(
                "UPDATE calls SET status=?,liability=?,usage=?,revision=?,settled=? WHERE key=?",
                (
                    data["status"],
                    liability,
                    json.dumps(usage),
                    response.get("model"),
                    utc(),
                    key,
                ),
            )
        return self._read(path, binding, questions)


def report(root):
    with closing(db(root)) as conn:
        rows = [
            dict(row)
            for row in conn.execute("SELECT * FROM calls ORDER BY started,key")
        ]
        total = sum(row["liability"] for row in rows)
        return dict(
            total_attempts=len(rows),
            provider_reported_usd=sum(
                Decimal(str(json.loads(r["usage"]).get("estimated_cost", 0)))
                for r in rows
                if r["usage"]
            ),
            upper_usd=Decimal(total) / 10**9,
            rows=rows,
            attempt_limit=MAX_ATTEMPTS,
            usd_limit=MAX_NANODOLLARS / 10**9,
        )
