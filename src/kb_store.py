from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

_FRONTMATTER_KEYS = frozenset(
    {"doc_id", "title", "category", "section", "tags", "updated_at"}
)
_H1_RE = re.compile(r"^#\s+(.+?)\s*$")
_H2_SPLIT_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)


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