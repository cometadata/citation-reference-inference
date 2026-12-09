"""Unified dataset/file loaders, incremental shard checkpoint/resume, and Hub upload."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import re
import threading
from typing import Any, Iterable, Iterator, Sequence

from .pdf_blocks import VisualBlock

logger = logging.getLogger(__name__)

_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9._-]+$")
_KNOWN_CITATION_FILE_SUFFIXES = frozenset({".txt", ".jsonl", ".json", ".parquet"})


@dataclass(frozen=True)
class CitationInput:
    """Normalized raw citation input record."""

    citation_id: str
    raw_citation: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DocumentInput:
    """Normalized PDF or pre-extracted visual-block document input record."""

    doc_id: str
    pdf_path: Path | None = None
    blocks: list[VisualBlock] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _first_optional_id(*candidates: Any) -> str | None:
    """Return the first non-None, non-blank ID candidate as a string (preserving 0)."""
    for cand in candidates:
        if cand is None or isinstance(cand, bool):
            continue
        text = str(cand).strip()
        if text != "":
            return text
    return None


def _first_id(*candidates: Any, fallback: str) -> str:
    """Return the first non-None, non-blank ID candidate as a string, or fallback."""
    found = _first_optional_id(*candidates)
    return found if found is not None else fallback


def _safe_path_exists(src_str: str) -> Path | None:
    """Safely check whether src_str refers to an existing local path without raising on prose."""
    if not src_str or "\n" in src_str or "\r" in src_str or "\x00" in src_str:
        return None
    try:
        candidate = Path(src_str)
        if candidate.exists():
            return candidate
    except (OSError, ValueError):
        return None
    return None


def _looks_like_file_path(src_str: str) -> bool:
    """Heuristic distinguishing local filesystem paths from raw citation strings with URLs."""
    if not src_str or "\n" in src_str or "\r" in src_str or "\x00" in src_str:
        return False
    lower = src_str.lower()
    if "http://" in lower or "https://" in lower or "ftp://" in lower:
        return False
    if src_str.startswith(("./", "../", "/", "~/", "\\")):
        return True
    if len(src_str) >= 3 and src_str[0].isalpha() and src_str[1] == ":" and src_str[2] in ("/", "\\"):
        return True
    return len(src_str.split()) <= 4


def _parse_hf_dataset_uri(source: str) -> str | None:
    trimmed = source.strip()
    if not trimmed or any(ch.isspace() for ch in trimmed):
        return None
    if trimmed.startswith("hf://datasets/"):
        rest = trimmed[len("hf://datasets/") :].strip("/")
        return rest or None
    if trimmed.startswith("hf://"):
        rest = trimmed[len("hf://") :].strip("/")
        return rest or None
    if trimmed.startswith("10."):
        return None
    if _HF_REPO_ID_RE.match(trimmed):
        return trimmed
    return None


def _coerce_visual_blocks(raw_blocks: Sequence[Any]) -> list[VisualBlock]:
    blocks: list[VisualBlock] = []
    for idx, item in enumerate(raw_blocks):
        if isinstance(item, VisualBlock):
            blocks.append(item)
        elif isinstance(item, dict):
            bbox_raw = item.get("bbox") or (0.0, 0.0, 0.0, 0.0)
            bbox = (
                float(bbox_raw[0]),
                float(bbox_raw[1]),
                float(bbox_raw[2]),
                float(bbox_raw[3]),
            )
            blocks.append(
                VisualBlock(
                    index=int(item.get("index", idx)),
                    page=int(item.get("page", 0)),
                    bbox=bbox,
                    text=str(item.get("text", "")),
                )
            )
        else:
            blocks.append(VisualBlock(index=idx, page=0, bbox=(0.0, 0.0, 0.0, 0.0), text=str(item)))
    return blocks


def _load_json_or_jsonl_records(path: Path) -> list[Any]:
    if path.suffix.lower() == ".jsonl":
        records: list[Any] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    records.append(json.loads(line))
        return records

    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        return [payload]
    raise ValueError(f"Expected JSON array or object in {path}, got {type(payload).__name__}")


def _load_parquet_records(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required to read Parquet files. Install with: pip install pyarrow"
        ) from exc
    table = pq.read_table(str(path))
    return table.to_pylist()


def _iter_hf_dataset_rows(repo_id: str, split: str) -> Iterator[dict[str, Any]]:
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "The Hugging Face 'datasets' package is required to load HF dataset URIs. "
            "Install with: pip install datasets"
        ) from exc
    ds = load_dataset(repo_id, split=split)
    for row in ds:
        yield dict(row)


def _load_hf_dataset_rows(repo_id: str, split: str) -> list[dict[str, Any]]:
    return list(_iter_hf_dataset_rows(repo_id, split))


def _doc_from_record(rec: dict[str, Any], idx: int, base_dir: Path | None = None) -> DocumentInput:
    doc_id = _first_id(rec.get("doc_id"), rec.get("id"), fallback=f"doc_{idx:06d}")
    pdf_raw = rec.get("pdf_path") or rec.get("path")
    pdf_path: Path | None = None
    if pdf_raw:
        candidate = Path(str(pdf_raw))
        if not candidate.is_absolute() and base_dir is not None:
            joined = base_dir / candidate
            if _safe_path_exists(str(joined)) is not None:
                candidate = joined
        pdf_path = candidate

    raw_blocks = rec.get("blocks")
    blocks = _coerce_visual_blocks(raw_blocks) if raw_blocks is not None else None
    meta = {k: v for k, v in rec.items() if k not in ("doc_id", "id", "pdf_path", "path", "blocks")}
    return DocumentInput(doc_id=doc_id, pdf_path=pdf_path, blocks=blocks, metadata=meta)


def _disambiguate_doc_ids(docs: list[DocumentInput]) -> list[DocumentInput]:
    """Ensure every loaded DocumentInput has a deterministic unique doc_id."""
    counts = Counter(d.doc_id for d in docs)
    if len(counts) == len(docs):
        return docs

    colliding_ids = {did for did, cnt in counts.items() if cnt > 1}
    rel_candidates: dict[int, str] = {}
    for did in colliding_ids:
        member_indices = [i for i, d in enumerate(docs) if d.doc_id == did]
        member_paths = [docs[i].pdf_path for i in member_indices]
        if all(p is not None for p in member_paths):
            abs_paths = [Path(os.path.abspath(str(p))) for p in member_paths]  # type: ignore[arg-type]
            if len(set(abs_paths)) == len(abs_paths):
                try:
                    common_parent = Path(os.path.commonpath([str(p.parent) for p in abs_paths]))
                    for idx, abs_p in zip(member_indices, abs_paths):
                        rel = abs_p.relative_to(common_parent).with_suffix("").as_posix()
                        if rel:
                            rel_candidates[idx] = rel
                except ValueError:
                    pass

    used_ids: set[str] = set()
    out: list[DocumentInput] = []
    for idx, doc in enumerate(docs):
        base_id = rel_candidates.get(idx, doc.doc_id)
        final_id = base_id
        if final_id in used_ids:
            dup_num = 1
            while f"{base_id}__dup{dup_num}" in used_ids:
                dup_num += 1
            final_id = f"{base_id}__dup{dup_num}"
        used_ids.add(final_id)
        if final_id == doc.doc_id:
            out.append(doc)
        else:
            out.append(
                DocumentInput(
                    doc_id=final_id,
                    pdf_path=doc.pdf_path,
                    blocks=doc.blocks,
                    metadata=dict(doc.metadata),
                )
            )
    return out


def _load_pdf_inputs_raw(
    source: str | Path | DocumentInput | Sequence[str | Path | DocumentInput | dict[str, Any]],
    *,
    split: str = "train",
) -> list[DocumentInput]:
    if isinstance(source, DocumentInput):
        return [source]

    if not isinstance(source, (str, Path)):
        docs: list[DocumentInput] = []
        for idx, item in enumerate(source):
            if isinstance(item, DocumentInput):
                docs.append(item)
            elif isinstance(item, dict):
                docs.append(_doc_from_record(item, idx))
            else:
                docs.extend(_load_pdf_inputs_raw(item, split=split))
        return docs

    src_str = str(source)
    path = _safe_path_exists(src_str)
    if path is not None:
        if path.is_dir():
            pdfs = sorted(p for p in path.rglob("*.pdf") if p.is_file())
            return [
                DocumentInput(doc_id=p.relative_to(path).with_suffix("").as_posix(), pdf_path=p)
                for p in pdfs
            ]
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return [DocumentInput(doc_id=path.stem, pdf_path=path)]
        if suffix in (".jsonl", ".json"):
            records = _load_json_or_jsonl_records(path)
            return [
                _doc_from_record(rec, idx, base_dir=path.parent)
                if isinstance(rec, dict)
                else DocumentInput(doc_id=Path(str(rec)).stem, pdf_path=Path(str(rec)))
                for idx, rec in enumerate(records)
            ]
        if suffix == ".parquet":
            records = _load_parquet_records(path)
            return [_doc_from_record(rec, idx, base_dir=path.parent) for idx, rec in enumerate(records)]
        raise ValueError(f"Unsupported document input file format: {path}")

    repo_id = _parse_hf_dataset_uri(src_str)
    if repo_id is not None:
        rows = _load_hf_dataset_rows(repo_id, split=split)
        return [_doc_from_record(row, idx) for idx, row in enumerate(rows)]

    raise FileNotFoundError(f"Document source not found: {source}")


def load_pdf_inputs(
    source: str | Path | DocumentInput | Sequence[str | Path | DocumentInput | dict[str, Any]],
    *,
    split: str = "train",
) -> list[DocumentInput]:
    """Load PDF paths or pre-extracted block documents from a file, directory, JSONL, or HF dataset."""
    return _disambiguate_doc_ids(_load_pdf_inputs_raw(source, split=split))


def _citation_from_record(
    rec: Any,
    idx: int,
    *,
    column: str = "raw_citation",
    id_column: str = "id",
) -> CitationInput:
    if isinstance(rec, CitationInput):
        return rec
    if isinstance(rec, str):
        return CitationInput(citation_id=f"cit_{idx:06d}", raw_citation=rec.strip())
    if isinstance(rec, dict):
        text = rec.get(column)
        if text is None:
            for fallback_col in ("raw_citation", "citation", "text", "reference"):
                if fallback_col in rec and rec[fallback_col] is not None:
                    text = rec[fallback_col]
                    break
        if text is None:
            raise ValueError(f"Record {idx} missing citation column {column!r}: keys={sorted(rec)}")
        cid = _first_id(
            rec.get(id_column),
            rec.get("citation_id"),
            rec.get("id"),
            fallback=f"cit_{idx:06d}",
        )
        meta = {k: v for k, v in rec.items() if k not in (column, id_column)}
        return CitationInput(citation_id=cid, raw_citation=str(text).strip(), metadata=meta)
    raise TypeError(f"Unsupported citation record type: {type(rec).__name__}")


def _iter_parquet_records(path: Path) -> Iterator[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required to read Parquet files. Install with: pip install pyarrow"
        ) from exc
    if hasattr(pq, "ParquetFile"):
        pf = pq.ParquetFile(str(path))
        for rg_idx in range(pf.num_row_groups):
            for row in pf.read_row_group(rg_idx).to_pylist():
                yield row
        return
    table = pq.read_table(str(path))
    for row in table.to_pylist():
        yield row


def iter_citation_inputs(
    source: str | Path | CitationInput | Iterable[str | CitationInput | dict[str, Any]],
    *,
    split: str = "train",
    column: str = "raw_citation",
    id_column: str = "id",
) -> Iterator[CitationInput]:
    """Lazily stream CitationInput items from a string, file, iterable, or HF dataset."""
    if isinstance(source, CitationInput):
        def _single_item() -> Iterator[CitationInput]:
            yield source

        return _single_item()

    if not isinstance(source, (str, Path)):
        def _from_iterable() -> Iterator[CitationInput]:
            for idx, item in enumerate(source):
                yield _citation_from_record(item, idx, column=column, id_column=id_column)

        return _from_iterable()

    src_str = str(source)
    if src_str.startswith("hf://"):
        repo_id = _parse_hf_dataset_uri(src_str)
        if repo_id is None:
            raise ValueError(f"Invalid Hugging Face dataset URI: {source!r}")

        def _from_hf_uri() -> Iterator[CitationInput]:
            for idx, row in enumerate(_iter_hf_dataset_rows(repo_id, split=split)):
                yield _citation_from_record(row, idx, column=column, id_column=id_column)

        return _from_hf_uri()

    path = _safe_path_exists(src_str)
    if path is not None:
        if path.is_dir():
            raise IsADirectoryError(f"Expected citation file, got directory: {path}")
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            raise ValueError("PDF inputs require 'segment' or 'pipeline', not 'parse'")
        if suffix == ".txt":
            def _from_txt() -> Iterator[CitationInput]:
                out_idx = 0
                with path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        cleaned = line.strip()
                        if cleaned:
                            yield CitationInput(citation_id=f"cit_{out_idx:06d}", raw_citation=cleaned)
                            out_idx += 1

            return _from_txt()
        if suffix == ".jsonl":
            def _from_jsonl() -> Iterator[CitationInput]:
                out_idx = 0
                with path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        if not line.strip():
                            continue
                        rec = json.loads(line)
                        yield _citation_from_record(rec, out_idx, column=column, id_column=id_column)
                        out_idx += 1

            return _from_jsonl()
        if suffix == ".json":
            records = _load_json_or_jsonl_records(path)

            def _from_json() -> Iterator[CitationInput]:
                for idx, rec in enumerate(records):
                    yield _citation_from_record(rec, idx, column=column, id_column=id_column)

            return _from_json()
        if suffix == ".parquet":
            def _from_parquet() -> Iterator[CitationInput]:
                for idx, rec in enumerate(_iter_parquet_records(path)):
                    yield _citation_from_record(rec, idx, column=column, id_column=id_column)

            return _from_parquet()
        raise ValueError(f"Unsupported citation file suffix: {path.suffix}")

    if isinstance(source, Path):
        if source.suffix.lower() == ".pdf":
            raise ValueError("PDF inputs require 'segment' or 'pipeline', not 'parse'")
        raise FileNotFoundError(f"Citation input file not found: {source}")

    if _looks_like_file_path(src_str):
        try:
            suffix = Path(src_str).suffix.lower()
        except ValueError:
            suffix = ""
        if suffix == ".pdf":
            raise ValueError("PDF inputs require 'segment' or 'pipeline', not 'parse'")
        if suffix in _KNOWN_CITATION_FILE_SUFFIXES:
            raise FileNotFoundError(f"Citation input file not found: {source}")

    repo_id = _parse_hf_dataset_uri(src_str)
    if repo_id is not None:
        def _from_hf_repo() -> Iterator[CitationInput]:
            for idx, row in enumerate(_iter_hf_dataset_rows(repo_id, split=split)):
                yield _citation_from_record(row, idx, column=column, id_column=id_column)

        return _from_hf_repo()

    cleaned = src_str.strip()
    def _from_raw_string() -> Iterator[CitationInput]:
        if cleaned:
            yield CitationInput(citation_id="cit_000000", raw_citation=cleaned)

    return _from_raw_string()


def load_citation_inputs(
    source: str | Path | CitationInput | Sequence[str | CitationInput | dict[str, Any]],
    *,
    split: str = "train",
    column: str = "raw_citation",
    id_column: str = "id",
) -> list[CitationInput]:
    """Load raw citations from a string, .txt, .jsonl, .json, .parquet, sequence, or HF dataset."""
    return list(iter_citation_inputs(source, split=split, column=column, id_column=id_column))


def _coerce_str_or_none(val: Any) -> str | None:
    if val is None:
        return None
    return str(val)


def _coerce_int_or_none(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _normalize_parsed_for_parquet(parsed: Any) -> dict[str, Any] | None:
    if not isinstance(parsed, dict):
        return None
    raw_authors = parsed.get("authors")
    authors: list[dict[str, str]] = []
    if isinstance(raw_authors, list):
        for item in raw_authors:
            if isinstance(item, dict):
                authors.append(
                    {
                        "surname": "" if item.get("surname") is None else str(item.get("surname")),
                        "given_names": "" if item.get("given_names") is None else str(item.get("given_names")),
                    }
                )
            elif item is not None:
                authors.append({"surname": str(item), "given_names": ""})
    return {
        "authors": authors,
        "collab": _coerce_str_or_none(parsed.get("collab")),
        "article_title": _coerce_str_or_none(parsed.get("article_title")),
        "source": _coerce_str_or_none(parsed.get("source")),
        "year": _coerce_str_or_none(parsed.get("year")),
        "volume": _coerce_str_or_none(parsed.get("volume")),
        "issue": _coerce_str_or_none(parsed.get("issue")),
        "fpage": _coerce_str_or_none(parsed.get("fpage")),
        "lpage": _coerce_str_or_none(parsed.get("lpage")),
        "doi": _coerce_str_or_none(parsed.get("doi")),
        "pmid": _coerce_str_or_none(parsed.get("pmid")),
        "publication_type": _coerce_str_or_none(parsed.get("publication_type")),
    }


def _normalize_citation_rec_for_parquet(rec: dict[str, Any]) -> dict[str, Any]:
    meta = rec.get("metadata")
    meta_json = (
        meta
        if isinstance(meta, str)
        else json.dumps(meta if meta is not None else {}, ensure_ascii=False)
    )
    return {
        "citation_id": str(rec.get("citation_id", "")),
        "raw_citation": str(rec.get("raw_citation", "")),
        "parsed": _normalize_parsed_for_parquet(rec.get("parsed")),
        "raw_output": str(rec.get("raw_output", "")),
        "valid_json": bool(rec.get("valid_json", False)),
        "schema_valid": bool(rec.get("schema_valid", False)),
        "retried_guided": bool(rec.get("retried_guided", False)),
        "finish_reason": str(rec.get("finish_reason", "stop")),
        "output_tokens": int(rec.get("output_tokens") or 0),
        "errors": [str(e) for e in (rec.get("errors") or [])],
        "doc_id": _coerce_str_or_none(rec.get("doc_id")),
        "ref_index": _coerce_int_or_none(rec.get("ref_index")),
        "split_subindex": _coerce_int_or_none(rec.get("split_subindex")),
        "metadata": meta_json,
    }


def _normalize_seg_rec_for_parquet(rec: dict[str, Any]) -> dict[str, Any]:
    refs_out: list[dict[str, Any]] = []
    for ref in rec.get("references") or []:
        if isinstance(ref, dict):
            refs_out.append(
                {
                    "ref_index": _coerce_int_or_none(ref.get("ref_index")) or 0,
                    "block_start": _coerce_int_or_none(ref.get("block_start")),
                    "block_end": _coerce_int_or_none(ref.get("block_end")),
                    "raw_citation": str(ref.get("raw_citation", "")),
                }
            )
    return {
        "doc_id": str(rec.get("doc_id", "")),
        "source_path": _coerce_str_or_none(rec.get("source_path")),
        "num_blocks": int(rec.get("num_blocks") or 0),
        "num_windows": int(rec.get("num_windows") or 0),
        "start": _coerce_int_or_none(rec.get("start")),
        "end": _coerce_int_or_none(rec.get("end")),
        "ref_starts": [
            int(x)
            for x in (rec.get("ref_starts") or [])
            if isinstance(x, int) and not isinstance(x, bool)
        ],
        "references": refs_out,
        "valid_json": bool(rec.get("valid_json", False)),
        "retried_guided": bool(rec.get("retried_guided", False)),
        "raw_outputs": [str(x) for x in (rec.get("raw_outputs") or [])],
        "errors": [str(x) for x in (rec.get("errors") or [])],
        "elapsed_s": float(rec.get("elapsed_s") or 0.0),
    }


def _normalize_pipe_rec_for_parquet(rec: dict[str, Any]) -> dict[str, Any]:
    seg_raw = rec.get("segmentation")
    cits_raw = rec.get("citations") or []
    return {
        "doc_id": str(rec.get("doc_id", "")),
        "source_path": _coerce_str_or_none(rec.get("source_path")),
        "segmentation": _normalize_seg_rec_for_parquet(seg_raw if isinstance(seg_raw, dict) else {}),
        "citations": [
            _normalize_citation_rec_for_parquet(c) for c in cits_raw if isinstance(c, dict)
        ],
    }


def _normalize_generic_value_for_parquet(val: Any) -> Any:
    if isinstance(val, dict):
        if not val:
            return "{}"
        return {
            k: (
                json.dumps(v, ensure_ascii=False)
                if k == "metadata" and isinstance(v, dict)
                else _normalize_generic_value_for_parquet(v)
            )
            for k, v in val.items()
        }
    if isinstance(val, list):
        return [_normalize_generic_value_for_parquet(x) for x in val]
    return val


def normalize_records_for_parquet(
    records: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str | None]:
    """Normalize shard records for stable PyArrow Parquet serialization across shards."""
    if not records:
        return [], None
    first = records[0]
    if (
        "citation_id" in first
        and "raw_citation" in first
        and "parsed" in first
        and "schema_valid" in first
    ):
        return [_normalize_citation_rec_for_parquet(r) for r in records], "citation"
    if (
        "doc_id" in first
        and "segmentation" in first
        and "citations" in first
        and isinstance(first.get("segmentation"), dict)
    ):
        return [_normalize_pipe_rec_for_parquet(r) for r in records], "pipeline"
    if (
        "doc_id" in first
        and "num_blocks" in first
        and "ref_starts" in first
        and "references" in first
    ):
        return [_normalize_seg_rec_for_parquet(r) for r in records], "segmentation"

    normalized: list[dict[str, Any]] = []
    for rec in records:
        out: dict[str, Any] = {}
        for k, v in rec.items():
            if k == "metadata" and isinstance(v, dict):
                out[k] = json.dumps(v, ensure_ascii=False)
            else:
                out[k] = _normalize_generic_value_for_parquet(v)
        normalized.append(out)
    return normalized, None


def _build_parquet_arrow_schema(pa: Any, record_kind: str | None) -> Any | None:
    if record_kind is None:
        return None
    author_struct = pa.struct(
        [
            pa.field("surname", pa.string()),
            pa.field("given_names", pa.string()),
        ]
    )
    parsed_struct = pa.struct(
        [
            pa.field("authors", pa.list_(author_struct)),
            pa.field("collab", pa.string()),
            pa.field("article_title", pa.string()),
            pa.field("source", pa.string()),
            pa.field("year", pa.string()),
            pa.field("volume", pa.string()),
            pa.field("issue", pa.string()),
            pa.field("fpage", pa.string()),
            pa.field("lpage", pa.string()),
            pa.field("doi", pa.string()),
            pa.field("pmid", pa.string()),
            pa.field("publication_type", pa.string()),
        ]
    )
    cit_fields = [
        pa.field("citation_id", pa.string()),
        pa.field("raw_citation", pa.string()),
        pa.field("parsed", parsed_struct),
        pa.field("raw_output", pa.string()),
        pa.field("valid_json", pa.bool_()),
        pa.field("schema_valid", pa.bool_()),
        pa.field("retried_guided", pa.bool_()),
        pa.field("finish_reason", pa.string()),
        pa.field("output_tokens", pa.int64()),
        pa.field("errors", pa.list_(pa.string())),
        pa.field("doc_id", pa.string()),
        pa.field("ref_index", pa.int64()),
        pa.field("split_subindex", pa.int64()),
        pa.field("metadata", pa.string()),
    ]
    if record_kind == "citation":
        return pa.schema(cit_fields)

    ref_struct = pa.struct(
        [
            pa.field("ref_index", pa.int64()),
            pa.field("block_start", pa.int64()),
            pa.field("block_end", pa.int64()),
            pa.field("raw_citation", pa.string()),
        ]
    )
    seg_fields = [
        pa.field("doc_id", pa.string()),
        pa.field("source_path", pa.string()),
        pa.field("num_blocks", pa.int64()),
        pa.field("num_windows", pa.int64()),
        pa.field("start", pa.int64()),
        pa.field("end", pa.int64()),
        pa.field("ref_starts", pa.list_(pa.int64())),
        pa.field("references", pa.list_(ref_struct)),
        pa.field("valid_json", pa.bool_()),
        pa.field("retried_guided", pa.bool_()),
        pa.field("raw_outputs", pa.list_(pa.string())),
        pa.field("errors", pa.list_(pa.string())),
        pa.field("elapsed_s", pa.float64()),
    ]
    if record_kind == "segmentation":
        return pa.schema(seg_fields)

    if record_kind == "pipeline":
        return pa.schema(
            [
                pa.field("doc_id", pa.string()),
                pa.field("source_path", pa.string()),
                pa.field("segmentation", pa.struct(seg_fields)),
                pa.field("citations", pa.list_(pa.struct(cit_fields))),
            ]
        )
    return None


class ShardCheckpointManager:
    """Incremental JSONL (+ optional Parquet) shard writer with idempotent crash/resume tracking."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        shard_size: int = 50000,
        resume: bool = True,
        write_parquet: bool = False,
        id_field: str = "id",
    ) -> None:
        if shard_size <= 0:
            raise ValueError(f"shard_size must be > 0, got {shard_size!r}")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = int(shard_size)
        self.resume = bool(resume)
        self.write_parquet = bool(write_parquet)
        self.id_field = id_field
        self.checkpoint_path = self.output_dir / "checkpoint.json"

        self._completed_ids: set[str] = set()
        self._shards: list[dict[str, Any]] = []
        self._next_shard_index = 0
        self._total_records = 0
        self._buffer: list[tuple[str, dict[str, Any]]] = []
        self._buffered_weight: int = 0
        self._flush_lock = threading.Lock()
        self._in_flush: bool = False
        self._flush_owner_tid: int | None = None
        self._deferred_exit_code: int | None = None

        if self.resume:
            self._load_existing_state()
        else:
            self._cleanup_existing_shards()

    def _cleanup_existing_shards(self) -> None:
        patterns = (
            "shard_*.jsonl",
            "shard_*.parquet",
            "shard_*.tmp",
            "checkpoint.json",
            "checkpoint.json.tmp",
        )
        for pattern in patterns:
            for path in self.output_dir.glob(pattern):
                if path.is_file():
                    try:
                        path.unlink()
                    except FileNotFoundError:
                        pass

    def _load_existing_state(self) -> None:
        if self.checkpoint_path.is_file():
            try:
                state = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
                self._completed_ids.update(str(x) for x in state.get("completed_ids", []))
                self._shards = list(state.get("shards", []))
                self._next_shard_index = int(state.get("next_shard_index", len(self._shards)))
                self._total_records = int(state.get("total_records", len(self._completed_ids)))
            except Exception as exc:
                logger.warning("Could not read checkpoint %s (%s); recovering from shards.", self.checkpoint_path, exc)

        # Recover any shards written before an abrupt termination prior to checkpoint update.
        shard_files = sorted(self.output_dir.glob("shard_*.jsonl"))
        recorded_names = {s.get("file") for s in self._shards}
        for shard_file in shard_files:
            stem = shard_file.stem
            try:
                shard_num = int(stem.split("_")[-1])
                self._next_shard_index = max(self._next_shard_index, shard_num + 1)
            except ValueError:
                pass
            if shard_file.name in recorded_names:
                continue
            count = 0
            with shard_file.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    item_id = _first_optional_id(
                        rec.get("_checkpoint_id"),
                        rec.get(self.id_field),
                        rec.get("doc_id"),
                        rec.get("citation_id"),
                        rec.get("id"),
                    )
                    if item_id is not None:
                        self._completed_ids.add(item_id)
                    count += 1
            if count > 0:
                self._shards.append({"file": shard_file.name, "count": count})
                self._total_records += count

    @property
    def completed_ids(self) -> frozenset[str]:
        return frozenset(self._completed_ids)

    @property
    def pending_count(self) -> int:
        return len(self._buffer)

    @property
    def in_flush(self) -> bool:
        return self._in_flush

    def request_deferred_exit(self, exit_code: int) -> None:
        """Record an exit code to raise as SystemExit as soon as the active flush finishes."""
        self._deferred_exit_code = int(exit_code)

    @property
    def total_records(self) -> int:
        return self._total_records

    @property
    def shard_files(self) -> list[Path]:
        return [self.output_dir / entry["file"] for entry in self._shards]

    def is_completed(self, item_id: str) -> bool:
        return str(item_id) in self._completed_ids

    def add_record(
        self,
        item_id: str,
        record: dict[str, Any],
        *,
        weight: int = 1,
    ) -> Path | None:
        """Buffer one record if not already completed, flushing automatically at shard_size."""
        key = str(item_id)
        if key in self._completed_ids:
            return None
        rec_weight = max(1, int(weight))
        self._completed_ids.add(key)
        self._buffer.append((key, record))
        self._buffered_weight += rec_weight
        if self._buffered_weight >= self.shard_size or len(self._buffer) >= self.shard_size:
            return self.flush()
        return None

    def add_records(self, items: Sequence[tuple[str, dict[str, Any]]]) -> list[Path]:
        """Buffer multiple (item_id, record) pairs and return paths of any flushed shards."""
        flushed: list[Path] = []
        for item_id, record in items:
            shard_path = self.add_record(item_id, record)
            if shard_path is not None:
                flushed.append(shard_path)
        return flushed

    def _write_checkpoint_atomic(self) -> None:
        payload = {
            "next_shard_index": self._next_shard_index,
            "total_records": self._total_records,
            "shards": self._shards,
            "completed_ids": sorted(self._completed_ids),
        }
        tmp_path = self.checkpoint_path.with_suffix(".json.tmp")
        if len(self._completed_ids) > 5000:
            serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
        else:
            serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        tmp_path.write_text(serialized, encoding="utf-8")
        os.replace(tmp_path, self.checkpoint_path)

    def _try_write_parquet(self, shard_jsonl_path: Path, records: list[dict[str, Any]]) -> Path | None:
        if not self.write_parquet:
            return None
        parquet_path = shard_jsonl_path.with_suffix(".parquet")
        tmp_parquet = parquet_path.with_name(f"{parquet_path.name}.tmp")
        try:
            import pyarrow as pa  # type: ignore
            import pyarrow.parquet as pq  # type: ignore

            norm_records, record_kind = normalize_records_for_parquet(records)
            schema = _build_parquet_arrow_schema(pa, record_kind)
            if schema is not None:
                table = pa.Table.from_pylist(norm_records, schema=schema)
            else:
                table = pa.Table.from_pylist(norm_records)
            pq.write_table(table, str(tmp_parquet))
            os.replace(tmp_parquet, parquet_path)
            return parquet_path
        except Exception as exc:
            if tmp_parquet.exists():
                try:
                    tmp_parquet.unlink()
                except OSError:
                    pass
            logger.warning("Skipping Parquet mirror for %s: %s", shard_jsonl_path.name, exc)
            return None

    def flush(self) -> Path | None:
        """Persist buffered records into the next numbered shard and atomically update checkpoint.json."""
        if not self._flush_lock.acquire(blocking=False):
            if self._in_flush and threading.get_ident() == self._flush_owner_tid:
                return None
            self._flush_lock.acquire()

        self._in_flush = True
        self._flush_owner_tid = threading.get_ident()
        try:
            if not self._buffer:
                return None

            shard_name = f"shard_{self._next_shard_index:05d}.jsonl"
            shard_path = self.output_dir / shard_name
            tmp_shard = self.output_dir / f"{shard_name}.tmp"

            records = [rec for _key, rec in self._buffer]
            with tmp_shard.open("w", encoding="utf-8") as fh:
                for rec in records:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            os.replace(tmp_shard, shard_path)

            parquet_path = self._try_write_parquet(shard_path, records)

            entry: dict[str, Any] = {"file": shard_name, "count": len(records)}
            if parquet_path is not None:
                entry["parquet_file"] = parquet_path.name
            self._shards.append(entry)
            self._next_shard_index += 1
            self._total_records += len(records)
            self._buffer.clear()
            self._buffered_weight = 0
            self._write_checkpoint_atomic()
            return shard_path
        finally:
            self._in_flush = False
            self._flush_owner_tid = None
            self._flush_lock.release()
            deferred = self._deferred_exit_code
            if deferred is not None:
                self._deferred_exit_code = None
                raise SystemExit(deferred)

    def iter_all_records(self) -> Iterator[dict[str, Any]]:
        """Yield all persisted shard records in shard order."""
        for shard_path in self.shard_files:
            if not shard_path.is_file():
                continue
            with shard_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        yield json.loads(line)

    def push_to_hub(
        self,
        repo_id: str,
        *,
        private: bool = True,
        token: str | None = None,
        commit_message: str = "Upload citation-reference-inference shards",
    ) -> str:
        """Flush buffered shards and upload output_dir to a Hugging Face dataset repository."""
        self.flush()
        try:
            from huggingface_hub import HfApi  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "huggingface-hub is required for push_to_hub. Install with: pip install huggingface-hub"
            ) from exc

        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
        return str(
            api.upload_folder(
                folder_path=str(self.output_dir),
                repo_id=repo_id,
                repo_type="dataset",
                commit_message=commit_message,
            )
        )

    def __enter__(self) -> ShardCheckpointManager:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.flush()
