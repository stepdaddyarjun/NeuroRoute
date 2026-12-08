"""Train / dev / test splits for the outcome matrix, and the guard that keeps training code away from test.

- Per source, stratified on each question's `stratum` (MMLU subject, final-1 category, product group, ...):
  shuffle with a fixed seed, then about 20% test, 20% dev, the rest train (rounded per stratum).
- The 20 final-1 held-out cases always go to test.
- data/matrix/splits/test.jsonl is FROZEN: its SHA-256 is pinned below (TEST_SPLIT_SHA256) and checked on load.
- Training code must use training_questions() / training_rows(); they never read test.jsonl and refuse test ids.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from neuroroute.matrix.sources import MATRIX_DIR, SEED, MatrixQuestion

SPLITS_DIR = MATRIX_DIR / "splits"
SPLIT_NAMES = ("train", "dev", "test")
FRACTIONS = {"test": 0.2, "dev": 0.2}
# Pinned after the first build (2026-12-07). Changing test.jsonl changes this hash, and loading then fails.
TEST_SPLIT_SHA256 = "53e420755c229e7f447b35828ac10e3b43a30e7397dc27e753774257c7580bb7"


class TestSplitAccessError(PermissionError):
    """Training code tried to read the frozen test split."""


class TestSplitChangedError(RuntimeError):
    """test.jsonl no longer matches the pinned SHA-256."""


def assign_splits(questions: Iterable[MatrixQuestion], seed: int = SEED) -> dict[str, str]:
    """question id -> train | dev | test."""
    groups: dict[tuple[str, str], list[MatrixQuestion]] = defaultdict(list)
    out: dict[str, str] = {}
    for q in questions:
        if q.source == "final1" and q.stratum.startswith("heldout:"):
            out[q.id] = "test"                       # final-1 held-out cases stay in test
            continue
        groups[(q.source, q.stratum)].append(q)
    for (source, stratum), qs in sorted(groups.items()):
        ids = sorted(q.id for q in qs)
        random.Random(f"{seed}:{source}:{stratum}").shuffle(ids)
        n_test = round(len(ids) * FRACTIONS["test"])
        n_dev = round(len(ids) * FRACTIONS["dev"])
        for i, qid in enumerate(ids):
            out[qid] = "test" if i < n_test else "dev" if i < n_test + n_dev else "train"
    return out


def split_lines(questions: Iterable[MatrixQuestion], assignment: dict[str, str], name: str) -> str:
    rows = sorted((q for q in questions if assignment[q.id] == name), key=lambda q: q.id)
    return "".join(json.dumps({"id": q.id, "source": q.source, "stratum": q.stratum}) + "\n" for q in rows)


def write_splits(questions: list[MatrixQuestion], out_dir: Path = SPLITS_DIR, seed: int = SEED) -> dict[str, str]:
    """Writes train/dev/test.jsonl; returns {split: sha256}."""
    assignment = assign_splits(questions, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in SPLIT_NAMES:
        text = split_lines(questions, assignment, name)
        (out_dir / f"{name}.jsonl").write_text(text, encoding="utf-8", newline="\n")
        hashes[name] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return hashes


def _read_ids(path: Path) -> list[str]:
    return [json.loads(x)["id"] for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def test_ids_for_guard(out_dir: Path = SPLITS_DIR, pinned: str | None = None) -> set[str]:
    """The test ids, ONLY so the guard can refuse them. Checks the pinned hash first."""
    path = out_dir / "test.jsonl"
    data = path.read_bytes().replace(b"\r\n", b"\n")      # same hash on Windows (autocrlf) and Linux
    want = TEST_SPLIT_SHA256 if pinned is None else pinned
    got = hashlib.sha256(data).hexdigest()
    if want != got:
        raise TestSplitChangedError(f"{path} changed: sha256 {got} != pinned {want}")
    return {json.loads(x)["id"] for x in data.decode("utf-8").splitlines() if x.strip()}


def load_split(name: str, out_dir: Path = SPLITS_DIR) -> list[str]:
    """Question ids of train or dev. Asking for test raises: training code never reads it."""
    if name == "test":
        raise TestSplitAccessError("the test split is frozen: training code may not read it "
                                   "(use evaluate_on_test in the final evaluation only)")
    if name not in SPLIT_NAMES:
        raise ValueError(f"unknown split {name!r}")
    return _read_ids(out_dir / f"{name}.jsonl")


def guarded_open(path: Path | str, out_dir: Path = SPLITS_DIR):
    """open() for training code: refuses the test split file."""
    p = Path(path).resolve()
    if p == (out_dir / "test.jsonl").resolve():
        raise TestSplitAccessError(f"training code may not open {p}")
    return open(p, encoding="utf-8")


def training_rows(rows: Iterable[dict], out_dir: Path = SPLITS_DIR, pinned: str | None = None) -> list[dict]:
    """Matrix result rows a learner may use: train + dev only. Any test row raises (never silently dropped, so a
    leak is noticed)."""
    allowed = set(load_split("train", out_dir)) | set(load_split("dev", out_dir))
    forbidden = test_ids_for_guard(out_dir, pinned)
    out = []
    for r in rows:
        qid = r["question_id"]
        if qid in forbidden:
            raise TestSplitAccessError(f"row for test question {qid} passed to training code")
        if qid in allowed:
            out.append(r)
    return out


def evaluate_on_test(out_dir: Path = SPLITS_DIR, pinned: str | None = None) -> list[str]:
    """For the FINAL evaluation only (a later prompt): the frozen test ids, hash-checked."""
    return sorted(test_ids_for_guard(out_dir, pinned))
