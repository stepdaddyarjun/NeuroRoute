"""Build the outcome-matrix questions + splits (one time). Downloads are free (no API key, no model call).

  .\\.venv\\Scripts\\python.exe scripts\\build_matrix_data.py            # download (once), sample, split, SOURCES.md
  .\\.venv\\Scripts\\python.exe scripts\\build_matrix_data.py --check    # rebuild in memory, compare with the files

Raw downloads: data/matrix/raw/ (not in git). Questions: data/matrix/questions/. Splits: data/matrix/splits/.
Once the test split is frozen (TEST_SPLIT_SHA256 pinned), files are not overwritten without --force.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neuroroute.matrix import sources as S  # noqa: E402
from neuroroute.matrix.routing_diff import FINAL1_CASE_FILES  # noqa: E402
from neuroroute.matrix.splits import SPLIT_NAMES, SPLITS_DIR, TEST_SPLIT_SHA256, write_splits  # noqa: E402


def raw_files() -> dict[str, list[tuple[Path, str]]]:
    """source -> [(local raw file, URL)]"""
    out = {
        "gsm8k": [(S.RAW_DIR / "gsm8k_test.jsonl", S.GSM8K_URL)],
        "truthfulqa": [(S.RAW_DIR / "truthfulqa_mc_task.json", S.TRUTHFULQA_URL)],
        "mmlu": [(S.RAW_DIR / f"mmlu_{s}_test.jsonl", S.HF_ROWS.format(dataset="cais/mmlu", config=s, offset="<page>"))
                 for s in S.MMLU_SUBJECTS],
        "arc": [(S.RAW_DIR / "arc_challenge_test.jsonl",
                 S.HF_ROWS.format(dataset="allenai/ai2_arc", config="ARC-Challenge", offset="<page>"))],
    }
    return out


def fetch_all() -> None:
    S.download(S.GSM8K_URL, S.RAW_DIR / "gsm8k_test.jsonl")
    S.download(S.TRUTHFULQA_URL, S.RAW_DIR / "truthfulqa_mc_task.json")
    for s in S.MMLU_SUBJECTS:
        S.download_hf_test("cais/mmlu", s, S.RAW_DIR / f"mmlu_{s}_test.jsonl")
    S.download_hf_test("allenai/ai2_arc", "ARC-Challenge", S.RAW_DIR / "arc_challenge_test.jsonl")


def build_questions() -> dict[str, list[S.MatrixQuestion]]:
    import json
    from neuroroute.benchmark.dataset import load_sources
    cases, sources = load_sources(FINAL1_CASE_FILES)
    tqa = json.loads((S.RAW_DIR / "truthfulqa_mc_task.json").read_text(encoding="utf-8"))
    return {
        "gsm8k": S.gsm8k_questions(S.read_jsonl(S.RAW_DIR / "gsm8k_test.jsonl")),
        "truthfulqa": S.truthfulqa_questions(tqa),
        "mmlu": S.mmlu_questions({s: S.read_jsonl(S.RAW_DIR / f"mmlu_{s}_test.jsonl") for s in S.MMLU_SUBJECTS}),
        "arc": S.arc_questions(S.read_jsonl(S.RAW_DIR / "arc_challenge_test.jsonl")),
        "product": S.product_questions(),
        "final1": S.final1_questions(cases, sources),
    }


def sources_md(qs: dict[str, list[S.MatrixQuestion]], split_hashes: dict[str, str], today: str) -> str:
    rel = lambda p: p.relative_to(S.ROOT).as_posix()  # noqa: E731
    lines = ["# Outcome-matrix sources", "",
             f"Built {today} with seed {S.SEED} by `scripts/build_matrix_data.py`. Downloads were made with httpx; "
             "only JSON / JSONL files were read, never pickle.", "",
             "## Raw downloads (data/matrix/raw/, NOT in git: re-download with the script)", "",
             "| file | URL | licence | SHA-256 |", "|---|---|---|---|"]
    for source, files in raw_files().items():
        for path, url in files:
            sha = S.sha256_file(path) if path.is_file() else "(not downloaded)"
            lines.append(f"| `{rel(path)}` | {url} | {S.LICENCES[source][1]} | `{sha}` |")
    lines += ["", "MMLU and ARC rows come from the Hugging Face dataset viewer API (`/rows`, 100 rows per page, "
              "all pages of the test split saved as one JSONL file with sorted keys).", "",
              "## Sampled questions (data/matrix/questions/, in git)", "",
              "| file | source | questions | licence | SHA-256 |", "|---|---|---|---|---|"]
    for source in qs:
        path = S.QUESTIONS_DIR / f"{source}.jsonl"
        lines.append(f"| `{rel(path)}` | {S.LICENCES[source][0]} | {len(qs[source])} | {S.LICENCES[source][1]} | "
                     f"`{S.sha256_text_file(path)}` |")
    lines += ["", "## Splits (data/matrix/splits/, in git)", "",
              "Per source, stratified on `stratum`: about 60% train, 20% dev, 20% test. The 20 final-1 held-out cases "
              "are always in test. **test.jsonl is frozen**: its SHA-256 is pinned in `neuroroute/matrix/splits.py` "
              "(`TEST_SPLIT_SHA256`) and training code refuses to read it.", "",
              "| split | SHA-256 |", "|---|---|"]
    lines += [f"| `{n}.jsonl` | `{split_hashes[n]}` |" for n in SPLIT_NAMES]
    lines += ["", "## Attribution", "", S.ARC_ATTRIBUTION, "",
              "GSM8K: Cobbe et al. 2021, OpenAI (MIT). TruthfulQA: Lin, Hilton, Evans 2021 (Apache-2.0). "
              "MMLU: Hendrycks et al. 2021 (MIT). Each question keeps its original text; options were lettered A, B, "
              "C, ... and one answer-format line was added. TruthfulQA MC1 options were shuffled (seeded) because "
              "the file always lists the true option first.", "",
              "The product questions (30) were written for NeuroRoute; the 10 high-risk ones are graded by a keyword "
              "rubric and marked `needs_audit`.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="rebuild in memory and compare with the committed files")
    ap.add_argument("--force", action="store_true", help="overwrite even though the test split is frozen")
    args = ap.parse_args(argv)

    fetch_all()
    qs = build_questions()
    texts = {src: "".join(q.model_dump_json() + "\n" for q in items) for src, items in qs.items()}
    if args.check:
        same = all((S.QUESTIONS_DIR / f"{s}.jsonl").read_text(encoding="utf-8") == t for s, t in texts.items())
        print("questions identical to the committed files" if same else "DIFFERENT from the committed files")
        return 0 if same else 1
    frozen = TEST_SPLIT_SHA256 != "PENDING" and (SPLITS_DIR / "test.jsonl").is_file()
    if frozen and not args.force:
        print("The test split is frozen; not overwriting (use --check, or --force if you really mean it).")
        return 1
    for src, items in qs.items():
        S.write_questions(src, items)
    allq = [q for items in qs.values() for q in items]
    hashes = write_splits(allq)
    (S.MATRIX_DIR / "SOURCES.md").write_text(sources_md(qs, hashes, date.today().isoformat()), encoding="utf-8",
                                             newline="\n")
    print({k: len(v) for k, v in qs.items()}, "total", len(allq))
    for n in SPLIT_NAMES:
        ids = (SPLITS_DIR / f"{n}.jsonl").read_text(encoding="utf-8").count("\n")
        print(f"{n}: {ids} questions  sha256 {hashes[n]}")
    test_sha = S.sha256_text_file(SPLITS_DIR / "test.jsonl")
    print(f"pin this in neuroroute/matrix/splits.py: TEST_SPLIT_SHA256 = \"{test_sha}\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
