"""Retrieval: BM25 over the local documents in data/docs/ (decision 7). No embeddings, no downloads.

Pipeline:
  ingest   -> read every .md file except README.md
  chunk    -> group paragraphs into ~120-word chunks; the last paragraph overlaps into the next chunk;
              each chunk is prefixed with its document title and section heading
  index    -> one BM25Okapi index, built ONCE when the Retriever is created (at app startup)
  retrieve -> top-k chunks for a query
  gate     -> relevance = w * normalised_top_score + (1 - w) * query_term_coverage  (threshold in config)
  context  -> "[doc:chunk] text" blocks, so the answer can cite its sources

Normalised score: BM25 scores have no fixed maximum, so the top score is divided by the sum of the
query terms' IDF weights (roughly the score of a chunk that contains every query word once).
Words not in the corpus count with the highest IDF, so off-topic questions score low.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from rank_bm25 import BM25Okapi

from neuroroute.core.config import ROOT, RetrievalSettings
from neuroroute.core.schemas import InputAnalysis, NodeStatus, PlanNode

STOPWORDS = frozenset("""
a an and are as at be been but by can could did do does for from had has have how i if in into is it its
me my no not of on or our please should so than that the their them then there these they this to was we
were what when where which who whom why will with would you your about tell give get much many any
""".split())

_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
_NUMBER = re.compile(r"[0-9]+(?:[.,][0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase words/numbers/product codes, minus stopwords and 1-letter tokens (e.g. the "s" of "Kestrel's").
    No stemming: tested in P3 and it raised false matches on this small corpus ("receipt" -> expense "receipts")."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str          # "<doc>:<n>", e.g. "02_leave_and_travel_policy:3"
    doc: str
    title: str
    section: str
    text: str

    def citation(self) -> str:
        return f"[{self.chunk_id}]"


@dataclass
class Hit:
    chunk: Chunk
    score: float


@dataclass
class RetrievalResult:
    query: str
    hits: list[Hit]
    top_score: float
    normalised_score: float
    coverage: float
    relevance: float
    relevant: bool
    matched_terms: list[str] = field(default_factory=list)
    missing_terms: list[str] = field(default_factory=list)

    def summary(self) -> str:
        ids = ", ".join(h.chunk.chunk_id for h in self.hits)
        return (f"{len(self.hits)} chunks ({ids}); relevance {self.relevance:.2f} "
                f"(score {self.normalised_score:.2f}, coverage {self.coverage:.2f}) -> "
                f"{'relevant' if self.relevant else 'NOT relevant'}")


def _paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def chunk_document(doc: str, text: str, max_words: int, overlap: int) -> list[Chunk]:
    """Paragraph chunking with overlap. Headings become context, not chunks of their own."""
    title = doc
    section = ""
    units: list[tuple[str, str]] = []           # (section, paragraph)
    for para in _paragraphs(text):
        if para.startswith("# "):
            title = para[2:].strip()
            continue
        if para.startswith("## "):
            first, _, rest = para.partition("\n")
            section = first[3:].strip()
            if not rest.strip():
                continue
            para = rest.strip()
        units.append((section, para))

    chunks: list[Chunk] = []
    i = 0
    while i < len(units):
        start = i
        words = 0
        group: list[tuple[str, str]] = []
        while i < len(units) and (not group or words + len(units[i][1].split()) <= max_words):
            group.append(units[i])
            words += len(units[i][1].split())
            i += 1
        sec = group[0][0]
        body = "\n\n".join(p for _, p in group)
        chunks.append(Chunk(chunk_id=f"{doc}:{len(chunks)}", doc=doc, title=title, section=sec,
                            text=f"{title} - {sec}\n{body}" if sec else f"{title}\n{body}"))
        if i < len(units) and overlap and i - overlap > start:
            i -= overlap
    return chunks


class Retriever:
    def __init__(self, chunks: list[Chunk], settings: RetrievalSettings) -> None:
        if not chunks:
            raise ValueError("no documents to index")
        self.settings = settings
        self.chunks = chunks
        self._tokens = [tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(self._tokens, k1=settings.bm25_k1, b=settings.bm25_b)
        self._max_idf = max(self.bm25.idf.values())
        self.available = True    # tells the estimator a real corpus exists

    @classmethod
    def from_dir(cls, settings: RetrievalSettings, docs_dir: Path | str | None = None) -> "Retriever":
        path = Path(docs_dir or settings.docs_dir)
        if not path.is_absolute():
            path = ROOT / path
        chunks: list[Chunk] = []
        for f in sorted(path.glob("*.md")):
            if f.name.lower() == "readme.md":
                continue
            chunks += chunk_document(f.stem, f.read_text(encoding="utf-8"), settings.chunk_max_words,
                                     settings.chunk_overlap_paragraphs)
        return cls(chunks, settings)

    @property
    def doc_count(self) -> int:
        return len({c.doc for c in self.chunks})

    # ------------------------------------------------------------ sub-question check (P4)
    def _part_coverage(self, part: str, hits: list[Hit]) -> float | None:
        """IDF-weighted share of the part's corpus words found in these chunks (None: no corpus words)."""
        words = [t for t in dict.fromkeys(tokenize(part)) if not _NUMBER.fullmatch(t) and t in self.bm25.idf]
        if not words:
            return None
        found: set[str] = set()
        for h in hits:
            found |= set(tokenize(h.chunk.text))
        total = sum(self.bm25.idf[t] for t in words)
        return sum(self.bm25.idf[t] for t in words if t in found) / total if total > 0 else None

    def part_check(self, query: str, result: RetrievalResult) -> list[dict]:
        """For a multi-part question: was every part found in the retrieved chunks?

        A part is MISSED when the retrieved chunks cover little of it (< part_missed_below) while a wider
        search (top part_check_k) covers most of it (>= part_found_at): the documents DO have it, the first
        retrieval just ranked the other part higher. This is a real, deterministic signal (no LLM).
        Single-part questions return [] (nothing to check)."""
        from neuroroute.analysis.analyzer import split_sub_questions   # local import: keeps module deps simple
        parts = split_sub_questions(query)
        if len(parts) < 2:
            return []
        cfg = self.settings
        wide_k = max(cfg.part_check_k, len(result.hits))
        wide = self.retrieve(query, wide_k).hits if wide_k > len(result.hits) else result.hits
        rows = []
        for part in parts:
            got, wide_got = self._part_coverage(part, result.hits), self._part_coverage(part, wide)
            missed = (got is not None and wide_got is not None
                      and got < cfg.part_missed_below and wide_got >= cfg.part_found_at)
            rows.append({"part": part, "coverage": None if got is None else round(got, 3),
                         "coverage_wide": None if wide_got is None else round(wide_got, 3),
                         "wide_k": wide_k, "missed": missed})
        return rows

    # ------------------------------------------------------------ search
    def retrieve(self, query: str, k: int = 3) -> RetrievalResult:
        terms = list(dict.fromkeys(tokenize(query)))   # unique, in order
        if not terms:
            return RetrievalResult(query, [], 0.0, 0.0, 0.0, 0.0, False)
        # Ranking uses every term (numbers help: "2025 revenue").
        scores = self.bm25.get_scores(terms)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        hits = [Hit(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]
        top = hits[0].score if hits else 0.0

        # Relevance uses WORD terms only, weighted by IDF (how specific a word is). Numbers alone are not
        # topical evidence ("17 * 23" must not match "17 safety functions"), and common words like
        # "each" or "change" must not outweigh a specific missing word like "notebooks".
        words = [t for t in terms if not _NUMBER.fullmatch(t)]
        found = set()
        for h in hits:
            found |= set(tokenize(h.chunk.text))
        matched = [t for t in terms if t in found]
        if not words or not any(t in found for t in words):
            normalised = coverage = relevance = 0.0
        else:
            idf = {t: self.bm25.idf.get(t, self._max_idf) for t in words}
            ideal = sum(idf.values())
            word_scores = self.bm25.get_scores(words)
            normalised = min(1.0, float(word_scores[order[0]]) / ideal) if hits and ideal > 0 else 0.0
            coverage = sum(idf[t] for t in words if t in found) / ideal
            w = self.settings.score_weight
            relevance = round(w * normalised + (1 - w) * coverage, 4)
        return RetrievalResult(query=query, hits=hits, top_score=round(top, 4), normalised_score=round(normalised, 4),
                               coverage=round(coverage, 4), relevance=relevance,
                               relevant=relevance >= self.settings.relevance_threshold,
                               matched_terms=matched, missing_terms=[t for t in terms if t not in found])

    def probe(self, query: str) -> float:
        """Cheap retrieval probe for the complexity estimator (no LLM): relevance of the top-3 chunks."""
        return self.retrieve(query, 3).relevance

    __call__ = probe   # a Retriever can be passed directly as the estimator's probe function

    def build_context(self, result: RetrievalResult) -> str:
        """Context block with [doc:chunk] citations, capped at max_context_chars."""
        parts: list[str] = []
        used = 0
        for h in result.hits:
            block = f"{h.chunk.citation()} {h.chunk.text}"
            if used + len(block) > self.settings.max_context_chars and parts:
                break
            parts.append(block[: self.settings.max_context_chars])
            used += len(block)
        return "\n\n".join(parts)

    # ------------------------------------------------------------ executor component
    def component(self, node: PlanNode, analysis: InputAnalysis, outputs: dict):
        from neuroroute.execution.executor import NodeOutput   # local import: avoids an import cycle
        k = int(node.params.get("top_k", 3))
        result = self.retrieve(analysis.text, k)
        parts = self.part_check(analysis.text, result)
        summary = result.summary()
        missed = [p["part"] for p in parts if p["missed"]]
        if missed:
            summary += f"; MISSED sub-question(s): {missed} (found in top {parts[0]['wide_k']})"
        return NodeOutput(
            status=NodeStatus.executed,
            text=summary,
            data={"reason": summary, "relevant": result.relevant, "relevance": result.relevance,
                  "top_k": k, "parts": parts,
                  "normalised_score": result.normalised_score, "coverage": result.coverage,
                  "chunks": [h.chunk.chunk_id for h in result.hits],
                  "scores": [round(h.score, 3) for h in result.hits],
                  "missing_terms": result.missing_terms,
                  "context": self.build_context(result) if result.relevant else ""},
        )
