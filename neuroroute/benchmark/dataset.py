"""The evaluation dataset: data/eval/cases.jsonl, one strictly validated case per line."""
from __future__ import annotations

import json
import re
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CASES = ROOT / "data" / "eval" / "cases.jsonl"
IMAGES_DIR = ROOT / "data" / "images"


class Category(StrEnum):
    simple = "simple"          # simple / conversational
    factual = "factual"        # general knowledge, not in the documents
    retrieval = "retrieval"    # answer only in data/docs
    math = "math"              # math / tool
    vision = "vision"          # image in data/images
    complex = "complex"        # complex / high-risk, needs verification


class GraderName(StrEnum):
    exact_number = "exact_number"          # a number in the answer within tolerance of `expected`
    contains_all = "contains_all"          # every phrase in `expected` appears
    contains_any = "contains_any"          # at least one phrase in `expected` appears
    regex = "regex"                        # `expected` is a regular expression that must match
    refusal_expected = "refusal_expected"  # the right answer is "the documents don't say" (or an abstain)
    llm_judge = "llm_judge"                # open-ended: an LLM checks `expected` key points. LABELLED, audited by hand


DETERMINISTIC = {GraderName.exact_number, GraderName.contains_all, GraderName.contains_any, GraderName.regex,
                 GraderName.refusal_expected}


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[A-Za-z0-9_\-]+$")
    category: Category
    input: str = Field(min_length=1)
    image: str | None = None               # file name in data/images
    expected: Any
    grader: GraderName
    tolerance: float | None = Field(default=None, ge=0)        # exact_number: absolute
    rel_tolerance: float | None = Field(default=None, ge=0)    # exact_number: relative to |expected|
    min_points: int | None = Field(default=None, ge=1)         # llm_judge: key points that must be covered
    notes: str = ""

    @model_validator(mode="after")
    def _check(self) -> "Case":
        g, e = self.grader, self.expected
        if g == GraderName.exact_number and (isinstance(e, bool) or not isinstance(e, (int, float))):
            raise ValueError(f"{self.id}: exact_number needs a numeric expected value")
        if g in (GraderName.contains_all, GraderName.contains_any, GraderName.llm_judge):
            if not isinstance(e, list) or not e or not all(isinstance(x, str) and x.strip() for x in e):
                raise ValueError(f"{self.id}: {g.value} needs a non-empty list of strings as expected")
        if g == GraderName.regex:
            if not isinstance(e, str):
                raise ValueError(f"{self.id}: regex needs a pattern string")
            re.compile(e)
        if g == GraderName.llm_judge and self.min_points is not None and self.min_points > len(e):
            raise ValueError(f"{self.id}: min_points is larger than the number of key points")
        if self.image is not None and not (IMAGES_DIR / self.image).is_file():
            raise ValueError(f"{self.id}: image {self.image!r} not found in data/images")
        if (self.category == Category.vision) != (self.image is not None):
            raise ValueError(f"{self.id}: vision cases (and only vision cases) need an image")
        return self


def load_cases(path: Path = DEFAULT_CASES) -> list[Case]:
    cases: list[Case] = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            cases.append(Case.model_validate(json.loads(line)))
        except Exception as exc:          # noqa: BLE001 - re-raised with the line number
            raise ValueError(f"{path}:{n}: invalid case: {exc}") from exc
    ids = [c.id for c in cases]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"{path}: duplicate case ids {dupes}")
    return cases


# P11: every benchmark row is tagged with the file its case came from
SOURCE_NAMES = {"cases.jsonl": "dev", "heldout.jsonl": "heldout"}


def source_name(path: Path | str) -> str:
    """dev = cases.jsonl (the cases the router was built on), heldout = heldout.jsonl (frozen, never tuned on);
    any other file = its stem. run.json files written on Windows store "data\\eval\\cases.jsonl": on Linux a
    backslash is not a folder separator, so both separators are accepted (Session 1 Linux fix)."""
    p = PurePosixPath(str(path).replace("\\", "/"))
    return SOURCE_NAMES.get(p.name, p.stem)


def load_sources(paths: list[Path]) -> tuple[list[Case], dict[str, str]]:
    """Cases of several files in order (file by file) + {case_id: source}. Refuses a case id used twice
    across files and two files with the same source name."""
    cases: list[Case] = []
    sources: dict[str, str] = {}
    names: dict[str, Path] = {}
    for path in paths:
        name = source_name(path)
        if name in names:
            raise ValueError(f"{path} and {names[name]} have the same source name {name!r}")
        names[name] = Path(path)
        for c in load_cases(path):
            if c.id in sources:
                raise ValueError(f"case id {c.id!r} is in {path} and in the {sources[c.id]!r} file")
            sources[c.id] = name
            cases.append(c)
    return cases, sources
