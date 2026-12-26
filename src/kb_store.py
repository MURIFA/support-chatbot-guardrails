from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.schemas import CitationRef

_FRONTMATTER_KEYS = frozenset(
    {"doc_id", "title", "category", "section", "tags", "updated_at"}
)
_H1_RE = re.compile(r"^#\s+(.+?)\s*$")
_H2_SPLIT_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
_TOKEN_RE = re.compile(r"[a-z0-9]+")

_DEFAULT_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "this",
        "to",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "you",
        "your",
    }
)


class KBDocument(BaseModel):
    """Validated knowledge-base article or section used for grounded retrieval."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    doc_id: str = Field(min_length=1, max_length=128)
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=20000)
    category: str = Field(default="general", min_length=1, max_length=64)
    section: str | None = Field(default=None, max_length=200)
    tags: tuple[str, ...] = ()
    updated_at: str | None = Field(default=None, max_length=32)

    @field_validator("category", mode="before")
    @classmethod
    def normalize_category(cls, value: object) -> str:
        if value is None:
            return "general"
        if not isinstance(value, str):
            raise ValueError("category must be a string.")
        cleaned = value.strip().lower()
        return cleaned or "general"

    @field_validator("section")
    @classmethod
    def normalize_section(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("tags", mode="before")
    @classmethod
    def normalize_tags(cls, value: object) -> tuple[str, ...]:
        if value is None:
            return ()
        if not isinstance(value, (list, tuple)):
            raise ValueError("tags must be a list of strings.")
        seen: set[str] = set()
        normalized: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError("Every tag must be a string.")
            tag = item.strip().lower()
            if tag and tag not in seen:
                seen.add(tag)
                normalized.append(tag)
        return tuple(normalized)

    @property
    def searchable_text(self) -> str:
        """Combined text surface indexed for retrieval."""
        parts = [self.title]
        if self.section:
            parts.append(self.section)
        parts.append(self.content)
        return "\n".join(parts)


class KBEmbedder(Protocol):
    """Minimal interface for optional dense embedding backends."""

    def embed_texts(self, texts: list[str]) -> Sequence[Sequence[float]]:
        """Return a 2D sequence of finite floats with shape (len(texts), dim)."""
        ...


@dataclass(frozen=True)
class KBHit:
    """A ranked KBDocument paired with its cosine similarity score."""

    document: KBDocument
    score: float

    def to_citation_ref(self) -> CitationRef:
        """Convert this hit directly into the strict Pydantic CitationRef contract."""
        return CitationRef(
            doc_id=self.document.doc_id,
            title=self.document.title,
            section=self.document.section,
            score=self.score,
        )


@dataclass(frozen=True)
class KBSearchOutcome:
    """Structured KB retrieval output with confidence gate and latency metrics."""

    query: str
    category: str | None
    results: list[KBHit]
    top_score: float | None
    min_score: float
    latency_ms: float

    @property
    def has_sufficient_evidence(self) -> bool:
        return len(self.results) > 0


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "section"


def _ensure_unique_doc_ids(docs: Sequence[KBDocument]) -> None:
    seen: set[str] = set()
    for doc in docs:
        if doc.doc_id in seen:
            raise ValueError(f"Duplicate KB doc_id detected: '{doc.doc_id}'.")
        seen.add(doc.doc_id)


def _parse_frontmatter(text: str, source_name: str) -> tuple[dict[str, Any], str]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.startswith("---\n"):
        return {}, normalized

    end_marker = normalized.find("\n---", 4)
    if end_marker == -1:
        raise ValueError(f"Unclosed Markdown frontmatter block in '{source_name}'.")

    after_marker = end_marker + 4
    if after_marker < len(normalized) and normalized[after_marker] != "\n":
        raise ValueError(
            f"Invalid frontmatter closing delimiter in '{source_name}'."
        )

    header = normalized[4:end_marker]
    body = normalized[after_marker:].lstrip("\n")

    metadata: dict[str, Any] = {}
    for line_no, raw_line in enumerate(header.splitlines(), start=2):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise ValueError(
                f"Malformed frontmatter line {line_no} in '{source_name}': '{raw_line}'."
            )
        key, raw_value = line.split(":", 1)
        key = key.strip().lower()
        if key not in _FRONTMATTER_KEYS:
            allowed = ", ".join(sorted(_FRONTMATTER_KEYS))
            raise ValueError(
                f"Unsupported frontmatter key '{key}' in '{source_name}'. "
                f"Allowed keys: {allowed}."
            )
        value = raw_value.strip()
        if key == "tags":
            stripped = value.strip("[]")
            metadata[key] = (
                [item.strip() for item in stripped.split(",") if item.strip()]
                if stripped
                else []
            )
        else:
            metadata[key] = value or None

    return metadata, body


def _extract_h1_title(text: str) -> tuple[str | None, str]:
    lines = text.splitlines()
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        match = _H1_RE.match(stripped)
        if match:
            remaining = "\n".join(lines[:idx] + lines[idx + 1 :]).strip()
            return match.group(1).strip(), remaining
        break
    return None, text.strip()


def load_kb_json(path: str | Path) -> list[KBDocument]:
    """Load and validate knowledge-base entries from a JSON array file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"KB JSON file not found: {file_path}")

    raw_data = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, list) or not raw_data:
        raise ValueError("KB JSON file must contain a non-empty array of objects.")

    docs = [KBDocument.model_validate(entry) for entry in raw_data]
    _ensure_unique_doc_ids(docs)
    return docs


def load_kb_markdown(path: str | Path) -> list[KBDocument]:
    """Load one or more KBDocument sections from a Markdown SOP/FAQ file.

    Supported optional YAML-style frontmatter keys:
    doc_id, title, category, section, tags, updated_at.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"KB Markdown file not found: {file_path}")

    raw_text = file_path.read_text(encoding="utf-8")
    meta, body = _parse_frontmatter(raw_text, source_name=file_path.name)

    base_doc_id = meta.get("doc_id") or _slugify(file_path.stem)
    category = meta.get("category") or "general"
    tags = meta.get("tags") or []
    updated_at = meta.get("updated_at")
    default_section = meta.get("section")
    title = meta.get("title")

    matches = list(_H2_SPLIT_RE.finditer(body))
    docs: list[KBDocument] = []

    if not matches:
        h1_title, body_without_h1 = _extract_h1_title(body)
        resolved_title = (
            title
            or h1_title
            or file_path.stem.replace("-", " ").replace("_", " ").title()
        )
        content = body_without_h1 if body_without_h1 else body.strip()
        if not content:
            raise ValueError(f"KB Markdown file '{file_path.name}' has no content.")
        docs.append(
            KBDocument(
                doc_id=base_doc_id,
                title=resolved_title,
                content=content,
                category=category,
                section=default_section,
                tags=tags,
                updated_at=updated_at,
            )
        )
        return docs

    preamble_raw = body[: matches[0].start()].strip()
    h1_title, preamble = _extract_h1_title(preamble_raw)
    resolved_title = (
        title
        or h1_title
        or file_path.stem.replace("-", " ").replace("_", " ").title()
    )

    slug_counts: dict[str, int] = {}

    def _next_doc_id(section_name: str) -> str:
        slug = _slugify(section_name)
        count = slug_counts.get(slug, 0) + 1
        slug_counts[slug] = count
        suffix = slug if count == 1 else f"{slug}-{count}"
        return f"{base_doc_id}#{suffix}"

    if preamble:
        overview_section = default_section or "Overview"
        docs.append(
            KBDocument(
                doc_id=_next_doc_id(overview_section),
                title=resolved_title,
                content=preamble,
                category=category,
                section=overview_section,
                tags=tags,
                updated_at=updated_at,
            )
        )

    for idx, match in enumerate(matches):
        heading = match.group(1).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        section_content = body[start:end].strip()
        if not section_content:
            continue
        docs.append(
            KBDocument(
                doc_id=_next_doc_id(heading),
                title=resolved_title,
                content=section_content,
                category=category,
                section=heading,
                tags=tags,
                updated_at=updated_at,
            )
        )

    if not docs:
        raise ValueError(
            f"KB Markdown file '{file_path.name}' produced zero non-empty sections."
        )

    _ensure_unique_doc_ids(docs)
    return docs


def load_kb_directory(directory: str | Path) -> list[KBDocument]:
    """Load and validate all .json and .md/.markdown KB files in sorted order."""
    dir_path = Path(directory)
    if not dir_path.is_dir():
        raise FileNotFoundError(f"KB directory not found: {dir_path}")

    docs: list[KBDocument] = []
    supported_files = sorted(
        path
        for path in dir_path.iterdir()
        if path.is_file() and path.suffix.lower() in {".json", ".md", ".markdown"}
    )
    if not supported_files:
        raise ValueError(
            f"No .json or .md KB files found in directory: {dir_path}"
        )

    for file_path in supported_files:
        if file_path.suffix.lower() == ".json":
            docs.extend(load_kb_json(file_path))
        else:
            docs.extend(load_kb_markdown(file_path))

    _ensure_unique_doc_ids(docs)
    return docs


def _tokenize(text: str, stopwords: frozenset[str]) -> list[str]:
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if raw in stopwords:
            continue
        if len(raw) >= 4 and raw.endswith("s") and not raw.endswith("ss"):
            stemmed = raw[:-1]
        else:
            stemmed = raw
        if stemmed not in stopwords:
            tokens.append(stemmed)
    return tokens


def _normalize_dense_matrix(
    raw_matrix: Sequence[Sequence[float]],
    expected_rows: int,
) -> list[tuple[float, ...]]:
    rows = list(raw_matrix)
    if len(rows) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} embedding rows, got {len(rows)}."
        )

    normalized: list[tuple[float, ...]] = []
    dim: int | None = None

    for row in rows:
        values = [float(val) for val in row]
        if dim is None:
            dim = len(values)
            if dim == 0:
                raise ValueError("Embedding dimension must be greater than 0.")
        elif len(values) != dim:
            raise ValueError(
                f"Inconsistent embedding dimension: expected {dim}, got {len(values)}."
            )

        if not all(math.isfinite(val) for val in values):
            raise ValueError("Embedding matrix contains NaN or infinite values.")

        norm = math.sqrt(sum(val * val for val in values))
        if norm == 0.0:
            raise ValueError("Embedding vectors must have non-zero norm.")

        normalized.append(tuple(val / norm for val in values))

    return normalized


class KBStore:
    """In-memory knowledge-base store with category pre-filtering and threshold gating."""

    def __init__(
        self,
        *,
        embedder: KBEmbedder | None = None,
        stopwords: frozenset[str] = _DEFAULT_STOPWORDS,
    ) -> None:
        self._embedder = embedder
        self._stopwords = stopwords
        self._docs: list[KBDocument] = []
        self._doc_ids: set[str] = set()

        # Sparse TF-IDF state (default zero-dependency backend)
        self._doc_tokens: list[Counter[str]] = []
        self._idf: dict[str, float] = {}
        self._tfidf_vectors: list[dict[str, float]] = []

        # Optional dense backend state
        self._dense_vectors: list[tuple[float, ...]] = []
        self._dimension: int | None = None

    def __len__(self) -> int:
        return len(self._docs)

    @property
    def backend(self) -> str:
        return "dense" if self._embedder is not None else "tfidf"

    @property
    def categories(self) -> tuple[str, ...]:
        return tuple(sorted({doc.category for doc in self._docs}))

    @property
    def dimension(self) -> int | None:
        return self._dimension

    @classmethod
    def from_directory(
        cls,
        directory: str | Path,
        *,
        embedder: KBEmbedder | None = None,
        stopwords: frozenset[str] = _DEFAULT_STOPWORDS,
    ) -> KBStore:
        """Build a KBStore directly from all .json and .md files in a directory."""
        store = cls(embedder=embedder, stopwords=stopwords)
        store.add_documents(load_kb_directory(directory))
        return store

    def _rebuild_tfidf(self) -> None:
        n_docs = len(self._doc_tokens)
        if n_docs == 0:
            self._idf = {}
            self._tfidf_vectors = []
            return

        df: Counter[str] = Counter()
        for counts in self._doc_tokens:
            df.update(counts.keys())

        self._idf = {
            token: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0
            for token, freq in df.items()
        }

        vectors: list[dict[str, float]] = []
        for counts in self._doc_tokens:
            if not counts:
                vectors.append({})
                continue
            weights = {
                token: (1.0 + math.log(freq)) * self._idf[token]
                for token, freq in counts.items()
            }
            norm = math.sqrt(sum(w * w for w in weights.values()))
            vectors.append(
                {token: w / norm for token, w in weights.items()} if norm > 0.0 else {}
            )
        self._tfidf_vectors = vectors

    def add_documents(self, docs: Sequence[KBDocument]) -> int:
        """Validate and atomically append KBDocument objects to the store."""
        incoming = list(docs)
        if not incoming:
            return 0

        _ensure_unique_doc_ids(incoming)
        for doc in incoming:
            if doc.doc_id in self._doc_ids:
                raise ValueError(f"KB doc_id already indexed: '{doc.doc_id}'.")

        if self._embedder is not None:
            raw_vectors = self._embedder.embed_texts(
                [doc.searchable_text for doc in incoming]
            )
            normalized = _normalize_dense_matrix(
                raw_vectors, expected_rows=len(incoming)
            )
            new_dim = len(normalized[0])
            if self._dimension is not None and new_dim != self._dimension:
                raise ValueError(
                    f"Embedding dimension mismatch: expected {self._dimension}, got {new_dim}."
                )
            self._dimension = new_dim
            self._dense_vectors.extend(normalized)
        else:
            self._doc_tokens.extend(
                Counter(_tokenize(doc.searchable_text, self._stopwords))
                for doc in incoming
            )
            self._rebuild_tfidf()

        self._docs.extend(incoming)
        self._doc_ids.update(doc.doc_id for doc in incoming)
        return len(incoming)

    def _default_min_score(self) -> float:
        return 0.25 if self._embedder is not None else 0.15

    def _score_tfidf(
        self,
        query: str,
        candidate_indices: list[int],
    ) -> list[tuple[int, float]]:
        tokens = _tokenize(query, self._stopwords)
        if not tokens:
            return [(idx, 0.0) for idx in candidate_indices]

        default_idf = math.log(1.0 + len(self._docs)) + 1.0
        query_counts = Counter(tokens)
        raw_weights = {
            token: (1.0 + math.log(freq)) * self._idf.get(token, default_idf)
            for token, freq in query_counts.items()
        }
        norm = math.sqrt(sum(w * w for w in raw_weights.values()))
        if norm == 0.0:
            return [(idx, 0.0) for idx in candidate_indices]

        query_vec = {token: w / norm for token, w in raw_weights.items()}
        scored: list[tuple[int, float]] = []
        for idx in candidate_indices:
            doc_vec = self._tfidf_vectors[idx]
            dot = sum(
                q_weight * doc_vec[token]
                for token, q_weight in query_vec.items()
                if token in doc_vec
            )
            clamped = max(-1.0, min(1.0, dot))
            scored.append((idx, clamped))
        return scored

    def _score_dense(
        self,
        query: str,
        candidate_indices: list[int],
    ) -> list[tuple[int, float]]:
        assert self._embedder is not None
        raw_query = self._embedder.embed_texts([query])
        query_matrix = _normalize_dense_matrix(raw_query, expected_rows=1)
        if self._dimension is not None and len(query_matrix[0]) != self._dimension:
            raise ValueError(
                f"Query embedding dimension mismatch: expected {self._dimension}, "
                f"got {len(query_matrix[0])}."
            )
        query_vec = query_matrix[0]
        scored: list[tuple[int, float]] = []
        for idx in candidate_indices:
            doc_vec = self._dense_vectors[idx]
            dot = sum(q_val * d_val for q_val, d_val in zip(query_vec, doc_vec))
            clamped = max(-1.0, min(1.0, dot))
            scored.append((idx, clamped))
        return scored

    def search(
        self,
        query: str,
        *,
        category: str | None = None,
        top_k: int = 3,
        min_score: float | None = None,
    ) -> KBSearchOutcome:
        """Retrieve top-k KB documents matching optional category and score threshold."""
        if not query or not query.strip():
            raise ValueError("query must not be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")

        active_min_score = (
            self._default_min_score() if min_score is None else float(min_score)
        )
        if not (-1.0 <= active_min_score <= 1.0):
            raise ValueError("min_score must be between -1.0 and 1.0.")

        normalized_category = (
            category.strip().lower() or None if category is not None else None
        )

        start = time.perf_counter()
        if normalized_category is not None:
            candidate_indices = [
                idx
                for idx, doc in enumerate(self._docs)
                if doc.category == normalized_category
            ]
        else:
            candidate_indices = list(range(len(self._docs)))

        if not candidate_indices:
            elapsed_ms = round((time.perf_counter() - start) * 1000, 3)
            return KBSearchOutcome(
                query=query.strip(),
                category=normalized_category,
                results=[],
                top_score=None,
                min_score=active_min_score,
                latency_ms=elapsed_ms,
            )

        if self._embedder is not None:
            scored = self._score_dense(query, candidate_indices)
        else:
            scored = self._score_tfidf(query, candidate_indices)

        scored.sort(key=lambda item: item[1], reverse=True)
        top_score = round(scored[0][1], 6)

        hits: list[KBHit] = []
        for idx, score in scored[:top_k]:
            if score >= active_min_score:
                hits.append(KBHit(document=self._docs[idx], score=round(score, 6)))

        elapsed_ms = round((time.perf_counter() - start) * 1000, 3)
        return KBSearchOutcome(
            query=query.strip(),
            category=normalized_category,
            results=hits,
            top_score=top_score,
            min_score=active_min_score,
            latency_ms=elapsed_ms,
        )