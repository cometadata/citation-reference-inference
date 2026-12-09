"""PyMuPDF visual block extraction, sliding-window chunking, stitching, and reference pre-splitting."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

PROMPT_OVERHEAD_TOKENS = 320

_NON_ASCII_BYTES = bytes(range(128, 256))
_ASCII_DIGIT_BYTES = b"0123456789"
_ASCII_PUNCT_NL_BYTES = b"\n\r!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
_FITZ_MODULE: Any | None = None

_RUNNING_HEADER_RE = re.compile(
    r"^(?:"
    r"\d{1,4}"
    r"|(?:page|p\.?|\u0441\u0442\u0440\.?|\u0441\.?|\u0635\u0641\u062d\u0629|\u9875)\s*\d{1,4}"
    r"|.+?\|\s*(?:vol\.?|v\.?|t\.?|p\.?|page)\s*\d+.*"
    r")$",
    re.IGNORECASE,
)
_LOWERCASE_ROMAN_RE = re.compile(
    r"^(?=[ivxlcdm]{1,6}$)(?:m{0,3})(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})$"
)
_DANGLING_RANGE_OR_LOCATOR_RE = re.compile(
    r"(?:\d\s*[-\u2013\u2014]|[\u2013\u2014]|[,:(/]|\b(?:p|pp|vol|no|iss)\.?)$",
    re.IGNORECASE,
)
_TRAILING_ALPHA_HYPHEN_RE = re.compile(r"([A-Za-z\u00C0-\u024F]+(?:-[A-Za-z\u00C0-\u024F]+)*)-$")
_COMPOUND_HYPHEN_PREFIXES = frozenset(
    {
        "self",
        "cross",
        "non",
        "quasi",
        "well",
        "ill",
        "all",
        "ex",
        "half",
        "high",
        "low",
        "open",
        "full",
        "part",
        "real",
        "co",
        "anti",
        "meta",
        "multi",
        "state-of",
        "end-to",
        "out-of",
        "up-to",
    }
)

# Conservative boundary patterns for concatenated multi-reference strings.
_AUTHOR_START_UPPER = (
    r"[A-Z\u00C0-\u024F\u0370-\u03FF\u0400-\u04FF\u0530-\u058F"
    r"\u0590-\u05FF\u0600-\u06FF\u0900-\u097F\u0E00-\u0E7F"
    r"\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]"
)
_NOBILIARY_PARTICLES = (
    r"(?:van|von|de|del|della|da|di|du|le|la|ten|ter|al|el|bin|ibn)"
    r"(?:[\s-]+(?:der|den|de|la|le|el))?[\s-]+[A-Z\u00C0-\u024F]"
)
_AUTHOR_START = rf"(?:{_AUTHOR_START_UPPER}|{_NOBILIARY_PARTICLES})"
_POST_URL_EXCLUDED_START = r"(?!(?:Accessed|Retrieved|Available|Online|Cited|Viewed)\b)"

_NEWLINE_NUMBERED_SPLIT_RE = re.compile(
    rf"(?<=[.\)\]\d/])\s*\n+\s*(?=(?:\[\d{{1,3}}\]|\(\d{{1,3}}\)|\d{{1,3}}\.)\s+{_AUTHOR_START})"
)
_INLINE_BRACKET_SPLIT_RE = re.compile(
    rf"(?<=[.\)\d/])\s+(?=\[\d{{1,3}}\]\s+{_AUTHOR_START})"
)
_DOI_OR_URL_NUMBERED_BOUNDARY_RE = re.compile(
    rf"(?:https?://\S+|10\.\d{{4,9}}/[^\s,;\"']+)\s+"
    rf"(?=(?:\[\d{{1,3}}\]|\d{{1,3}}\.)\s+{_POST_URL_EXCLUDED_START}{_AUTHOR_START})"
)
_LEADING_NUM_RE = re.compile(r"^\s*(\d{1,3})\.\s+")
_INLINE_DOT_NUM_RE = re.compile(
    rf"(?<=[.\)\d])\s+(\d{{1,3}})\.\s+(?={_AUTHOR_START})"
)
_ARCHIVAL_BRACKET_RE = re.compile(
    r"(?:^|[\s,;(])(?:box|folder|item|note|no\.?|nr\.?)(?:\s+\d+[a-z]?)?\.?$",
    re.IGNORECASE,
)
_CITATION_MARKER_RE = re.compile(r"(?:\b(?:1[5-9]\d{2}|20\d{2})\b|https?://|10\.\d{4,9}/|[.)]$)")
_LOCATOR_ABBREVS = frozenset(
    {
        "vol.",
        "v.",
        "t.",
        "\u0442.",
        "\u0442\u043e\u043c",
        "bd.",
        "jg.",
        "h.",
        "no.",
        "nr.",
        "iss.",
        "pt.",
        "ch.",
        "cap.",
        "sec.",
        "art.",
        "\u0432\u044b\u043f.",
        "\u0447.",
        "\u043a\u043d.",
        "\u0441.",
        "p.",
        "pp.",
        "s.",
        "ed.",
        "fig.",
        "tab.",
    }
)
_EDITION_OR_MONTH_WORDS = frozenset(
    {
        "auflage",
        "aufl.",
        "ausgabe",
        "band",
        "bd.",
        "teil",
        "abschnitt",
        "kapitel",
        "senat",
        "kammer",
        "ed.",
        "edici\u00f3n",
        "edi\u00e7\u00e3o",
        "edition",
        "\u0438\u0437\u0434.",
        "\u0438\u0437\u0434\u0430\u043d\u0438\u0435",
        "\u0442\u043e\u043c",
        "\u0432\u044b\u043f\u0443\u0441\u043a",
        "\u0447\u0430\u0441\u0442\u044c",
        "januar",
        "februar",
        "m\u00e4rz",
        "april",
        "mai",
        "juni",
        "juli",
        "august",
        "september",
        "oktober",
        "november",
        "dezember",
    }
)
_POST_URL_EXCLUDED_WORDS = frozenset(
    {"accessed", "retrieved", "available", "online", "cited", "viewed"}
)


@dataclass(frozen=True, slots=True)
class VisualBlock:
    """Single PyMuPDF text block with global index, page number, and bounding box."""

    index: int
    page: int
    bbox: tuple[float, float, float, float]
    text: str


def _get_fitz() -> Any:
    """Lazily import and cache the PyMuPDF module."""
    global _FITZ_MODULE
    if _FITZ_MODULE is None:
        try:
            import pymupdf as fitz_mod  # type: ignore
        except ImportError:
            try:
                import fitz as fitz_mod  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "PyMuPDF (pymupdf) is required to extract visual blocks from PDFs. "
                    "Install with: pip install pymupdf"
                ) from exc
        _FITZ_MODULE = fitz_mod
    return _FITZ_MODULE


def _extract_back_matter_task(task: tuple[str, float]) -> list[VisualBlock]:
    """Top-level picklable worker entry point for spawned Stage 0 PDF extraction."""
    pdf_path, back_fraction = task
    return extract_back_matter_blocks(pdf_path, back_fraction=back_fraction)


def _normalize_block_text(raw_text: str) -> str:
    """Collapse internal horizontal whitespace while keeping explicit line structure."""
    lines = [" ".join(line.split()) for line in raw_text.splitlines()]
    non_empty = [line for line in lines if line]
    return "\n".join(non_empty)


def extract_back_matter_blocks(
    pdf_path_or_bytes: str | Path | bytes,
    back_fraction: float = 0.65,
) -> list[VisualBlock]:
    """Extract reading-order PyMuPDF visual text blocks from the back fraction of a PDF."""
    if not (0.0 < back_fraction <= 1.0):
        raise ValueError(f"back_fraction must be in (0.0, 1.0], got {back_fraction!r}")

    fitz = _get_fitz()

    if isinstance(pdf_path_or_bytes, (bytes, bytearray)):
        doc = fitz.open(stream=bytes(pdf_path_or_bytes), filetype="pdf")
    else:
        doc = fitz.open(str(pdf_path_or_bytes))

    try:
        num_pages = len(doc)
        if num_pages == 0:
            return []

        start_page = min(num_pages - 1, int(math.floor(num_pages * (1.0 - back_fraction))))
        blocks: list[VisualBlock] = []
        next_index = 0

        for page_idx in range(start_page, num_pages):
            page = doc[page_idx]
            try:
                raw_blocks = page.get_text("blocks", sort=True)
            except TypeError:
                raw_blocks = sorted(
                    page.get_text("blocks"),
                    key=lambda b: (round(float(b[1]), 1), round(float(b[0]), 1)),
                )

            for raw in raw_blocks:
                block_type = raw[6] if len(raw) > 6 else 0
                if block_type != 0:
                    continue
                cleaned = _normalize_block_text(str(raw[4]))
                if not cleaned:
                    continue
                bbox = (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
                blocks.append(VisualBlock(index=next_index, page=page_idx, bbox=bbox, text=cleaned))
                next_index += 1
        return blocks
    finally:
        doc.close()


def _truncate_text_to_token_budget(
    text: str,
    max_body_tokens: int,
    *,
    prefix: str = "[0] ",
    tokenizer: Any | None = None,
) -> str:
    """Truncate a single oversized block's prompt text so f'{prefix}{out}' fits max_body_tokens."""
    if _estimate_body_tokens(f"{prefix}{text}", tokenizer=tokenizer) <= max_body_tokens:
        return text
    suffix = " ..."
    if _estimate_body_tokens(f"{prefix}{suffix}", tokenizer=tokenizer) > max_body_tokens:
        suffix = ""
    lo = 0
    hi = len(text)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = text[:mid].rstrip()
        probe = f"{prefix}{cand}{suffix}" if cand else f"{prefix}{suffix}"
        if _estimate_body_tokens(probe, tokenizer=tokenizer) <= max_body_tokens:
            best = f"{cand}{suffix}" if cand else suffix.strip()
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def format_numbered_blocks(
    blocks: Sequence[VisualBlock | str],
    *,
    max_tokens: int | None = None,
    tokenizer: Any | None = None,
) -> str:
    """Format blocks as local sequential [0] ..., [1] ... lines matching training input."""
    lines: list[str] = []
    body_budget = (
        max(1, max_tokens - PROMPT_OVERHEAD_TOKENS)
        if max_tokens is not None
        else None
    )
    for local_idx, blk in enumerate(blocks):
        text = blk.text if isinstance(blk, VisualBlock) else str(blk)
        if body_budget is not None and len(blocks) == 1:
            text = _truncate_text_to_token_budget(
                text,
                body_budget,
                prefix=f"[{local_idx}] ",
                tokenizer=tokenizer,
            )
        lines.append(f"[{local_idx}] {text}")
    return "\n".join(lines)


def _estimate_body_tokens(text: str, tokenizer: Any | None = None) -> int:
    if not text:
        return 0
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        try:
            return len(tokenizer.encode(text, add_special_tokens=False))
        except TypeError:
            return len(tokenizer.encode(text))

    raw = text.encode("utf-8")
    utf8_len = len(raw)
    if utf8_len == len(text):
        ascii_bytes = raw
        non_ascii_bytes = 0
    else:
        ascii_bytes = raw.translate(None, _NON_ASCII_BYTES)
        non_ascii_bytes = utf8_len - len(ascii_bytes)

    ascii_len = len(ascii_bytes)
    ascii_digits = ascii_len - len(ascii_bytes.translate(None, _ASCII_DIGIT_BYTES))
    ascii_punct_or_nl = ascii_len - len(ascii_bytes.translate(None, _ASCII_PUNCT_NL_BYTES))
    ascii_other = max(0, ascii_len - ascii_digits - ascii_punct_or_nl)

    qwen_est = int(
        math.ceil(
            ascii_digits * 1.0
            + ascii_punct_or_nl * 0.75
            + ascii_other * 0.28
            + non_ascii_bytes * 0.55
        )
    )
    return max(len(text) // 3, int(utf8_len * 0.36), qwen_est)


def estimate_tokens(text: str, tokenizer: Any | None = None) -> int:
    """Conservative BPE token estimator including ~320-token system prompt overhead."""
    if not text:
        return 0
    return _estimate_body_tokens(text, tokenizer=tokenizer) + PROMPT_OVERHEAD_TOKENS


def build_sliding_windows_with_text(
    blocks: Sequence[VisualBlock],
    max_window_tokens: int = 14500,
    overlap_blocks: int = 30,
    *,
    tokenizer: Any | None = None,
) -> tuple[list[list[VisualBlock]], list[str]]:
    """Slice long visual block sequences into overlapping windows and return formatted prompt text."""
    if max_window_tokens <= PROMPT_OVERHEAD_TOKENS:
        raise ValueError(
            f"max_window_tokens must exceed {PROMPT_OVERHEAD_TOKENS}, got {max_window_tokens!r}"
        )
    if overlap_blocks < 0:
        raise ValueError(f"overlap_blocks must be >= 0, got {overlap_blocks!r}")
    if not blocks:
        return [], []

    block_list = list(blocks)
    full_text = format_numbered_blocks(block_list)
    if (
        len(full_text.encode("utf-8")) + PROMPT_OVERHEAD_TOKENS <= max_window_tokens
        or estimate_tokens(full_text, tokenizer=tokenizer) <= max_window_tokens
    ):
        return [block_list], [full_text]

    body_budget = max_window_tokens - PROMPT_OVERHEAD_TOKENS
    lines = [f"[{i}] {blk.text}\n" for i, blk in enumerate(block_list)]
    block_costs: list[int] | None = None
    if tokenizer is not None and callable(tokenizer):
        try:
            batch = tokenizer(
                lines,
                add_special_tokens=False,
                return_attention_mask=False,
            )
            batch_ids = (
                batch["input_ids"]
                if isinstance(batch, Mapping)
                else getattr(batch, "input_ids", None)
            )
            if isinstance(batch_ids, (list, tuple)) and len(batch_ids) == len(lines):
                block_costs = [len(ids) + 1 for ids in batch_ids]
        except Exception:
            block_costs = None

    if block_costs is None:
        block_costs = [
            _estimate_body_tokens(line, tokenizer=tokenizer) + 1
            for line in lines
        ]

    windows: list[list[VisualBlock]] = []
    window_texts: list[str] = []
    n = len(block_list)
    pos = 0
    while pos < n:
        end = pos
        acc_tokens = 0
        while end < n:
            cost = block_costs[end]
            # Always take at least one block so an oversized single block still advances.
            if end > pos and acc_tokens + cost > body_budget:
                break
            acc_tokens += cost
            end += 1

        win_slice = list(block_list[pos:end])
        win_text = format_numbered_blocks(win_slice)
        if len(win_slice) == 1 and estimate_tokens(win_text, tokenizer=tokenizer) > max_window_tokens:
            blk = win_slice[0]
            capped_text = _truncate_text_to_token_budget(
                blk.text,
                body_budget,
                prefix="[0] ",
                tokenizer=tokenizer,
            )
            win_slice = [
                VisualBlock(
                    index=blk.index,
                    page=blk.page,
                    bbox=blk.bbox,
                    text=capped_text,
                )
            ]
            win_text = format_numbered_blocks(win_slice)

        windows.append(win_slice)
        window_texts.append(win_text)
        if end >= n:
            break

        # Walk backward from block `end` so the next window strictly advances end (> prev_end)
        # while keeping up to overlap_blocks shared context whenever token budget allows.
        min_next_pos = max(pos + 1, end - overlap_blocks)
        cand_pos = end
        acc_back = min(block_costs[end], body_budget)
        while cand_pos - 1 >= min_next_pos and acc_back + block_costs[cand_pos - 1] <= body_budget:
            cand_pos -= 1
            acc_back += block_costs[cand_pos]
        pos = cand_pos

    return windows, window_texts


def build_sliding_windows(
    blocks: Sequence[VisualBlock],
    max_window_tokens: int = 14500,
    overlap_blocks: int = 30,
    *,
    tokenizer: Any | None = None,
) -> list[list[VisualBlock]]:
    """Slice long visual block sequences into overlapping windows within max_window_tokens."""
    windows, _ = build_sliding_windows_with_text(
        blocks,
        max_window_tokens=max_window_tokens,
        overlap_blocks=overlap_blocks,
        tokenizer=tokenizer,
    )
    return windows


def _map_window_pred_to_global(
    window: Sequence[VisualBlock],
    pred: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not window or not isinstance(pred, dict):
        return None
    start = pred.get("start")
    end = pred.get("end")
    ref_starts = pred.get("ref_starts")
    if start is None or end is None or not isinstance(ref_starts, list):
        return None
    if (
        not isinstance(start, int)
        or isinstance(start, bool)
        or not isinstance(end, int)
        or isinstance(end, bool)
    ):
        return None

    max_local = len(window) - 1
    l_start = max(0, min(start, max_local))
    l_end = max(0, min(end, max_local))
    if l_start > l_end:
        return None

    global_start = window[l_start].index
    global_end = window[l_end].index
    global_refs = sorted(
        {
            window[idx].index
            for idx in ref_starts
            if isinstance(idx, int) and not isinstance(idx, bool) and l_start <= idx <= l_end
        }
    )
    return {
        "start": global_start,
        "end": global_end,
        "ref_starts": global_refs,
    }


def stitch_window_segmentations(
    window_blocks: Sequence[Sequence[VisualBlock]],
    window_preds: Sequence[dict[str, Any] | None],
) -> dict[str, Any]:
    """Map local window predictions to global block indices and reconcile overlapping regions.

    When two consecutive overlapping windows both detect references, ownership splits at
    the midpoint of their shared block range so truncated edge fragments do not duplicate
    or shift reference boundaries.
    """
    if len(window_blocks) != len(window_preds):
        raise ValueError(
            f"window_blocks ({len(window_blocks)}) and window_preds ({len(window_preds)}) length mismatch"
        )
    if not window_blocks:
        return {"start": None, "end": None, "ref_starts": []}

    mapped: list[dict[str, Any] | None] = [
        _map_window_pred_to_global(win, pred)
        for win, pred in zip(window_blocks, window_preds)
    ]

    if not any(m is not None for m in mapped):
        return {"start": None, "end": None, "ref_starts": []}

    if len(mapped) == 1:
        single = mapped[0]
        if single is None:
            return {"start": None, "end": None, "ref_starts": []}
        return single

    # Compute midpoint ownership cutoffs between consecutive active overlapping windows.
    num_win = len(window_blocks)
    cutoffs: dict[int, int] = {}
    for w in range(num_win - 1):
        if mapped[w] is None or mapped[w + 1] is None:
            continue
        if not window_blocks[w] or not window_blocks[w + 1]:
            continue
        overlap_lo = window_blocks[w + 1][0].index
        overlap_hi = window_blocks[w][-1].index
        if overlap_lo <= overlap_hi:
            cutoffs[w] = (overlap_lo + overlap_hi) // 2

    kept_refs: set[int] = set()
    per_win_kept_refs: list[list[int]] = [[] for _ in range(num_win)]
    for w, g_pred in enumerate(mapped):
        if g_pred is None:
            continue
        own_lo = cutoffs[w - 1] + 1 if (w - 1) in cutoffs else None
        own_hi = cutoffs[w] if w in cutoffs else None
        w_refs = [
            rs
            for rs in g_pred["ref_starts"]
            if (own_lo is None or rs >= own_lo) and (own_hi is None or rs <= own_hi)
        ]
        per_win_kept_refs[w] = w_refs
        kept_refs.update(w_refs)

    kept_starts: list[int] = []
    kept_ends: list[int] = []
    for w, g_pred in enumerate(mapped):
        if g_pred is None:
            continue
        own_lo = cutoffs[w - 1] + 1 if (w - 1) in cutoffs else None
        own_hi = cutoffs[w] if w in cutoffs else None

        span_lo = g_pred["start"] if own_lo is None else max(g_pred["start"], own_lo)
        span_hi = g_pred["end"] if own_hi is None else min(g_pred["end"], own_hi)

        w_kept = per_win_kept_refs[w]
        if w_kept and own_hi is not None:
            last_owned = w_kept[-1]
            later_in_w = [rs for rs in g_pred["ref_starts"] if rs > last_owned]
            if later_in_w:
                owned_tail_end = min(g_pred["end"], later_in_w[0] - 1)
            else:
                owned_tail_end = g_pred["end"]
            if w + 1 < num_win and per_win_kept_refs[w + 1]:
                owned_tail_end = min(owned_tail_end, per_win_kept_refs[w + 1][0] - 1)
            span_hi = max(span_hi, owned_tail_end)

        if span_lo <= span_hi:
            kept_starts.append(span_lo)
            kept_ends.append(span_hi)

    sorted_refs = sorted(kept_refs)
    if not kept_starts and not sorted_refs:
        return {"start": None, "end": None, "ref_starts": []}

    global_start = min(kept_starts) if kept_starts else sorted_refs[0]
    global_end = max(kept_ends) if kept_ends else sorted_refs[-1]
    if sorted_refs:
        global_start = min(global_start, sorted_refs[0])
        global_end = max(global_end, sorted_refs[-1])

    return {
        "start": global_start,
        "end": global_end,
        "ref_starts": sorted_refs,
    }


def is_running_header(text: str) -> bool:
    """Return True if a continuation block looks like a bare page number or running header."""
    stripped = " ".join(text.split())
    if not stripped:
        return True
    if len(stripped) > 120:
        return False
    return bool(_RUNNING_HEADER_RE.match(stripped) or _LOWERCASE_ROMAN_RE.match(stripped))


def _trailing_token_is_url_or_doi(text: str) -> bool:
    tokens = text.split()
    if not tokens:
        return False
    tail = tokens[-1].lstrip("([{\"'<").lower()
    return tail.startswith(("http://", "https://", "www.", "doi:", "10."))


def _merge_wrapped_lines(segments: Sequence[str]) -> str:
    """Merge wrapped intra-block or inter-block segments while preserving URLs and compounds."""
    cleaned = [" ".join(seg.split()) for seg in segments if seg and seg.strip()]
    if not cleaned:
        return ""
    merged = cleaned[0]
    for nxt in cleaned[1:]:
        if merged.endswith("/") and _trailing_token_is_url_or_doi(merged):
            merged = merged + nxt
        elif merged.endswith("-") and not merged.endswith(" -"):
            if _trailing_token_is_url_or_doi(merged):
                merged = merged + nxt
            else:
                match = _TRAILING_ALPHA_HYPHEN_RE.search(merged)
                prefix = match.group(1) if match else ""
                keep_hyphen = (
                    not (nxt[:1].isalpha() and nxt[:1].islower())
                    or not prefix
                    or len(prefix) == 1
                    or prefix.lower() in _COMPOUND_HYPHEN_PREFIXES
                )
                if keep_hyphen:
                    merged = merged + nxt
                else:
                    merged = merged[:-1] + nxt
        else:
            merged = f"{merged} {nxt}"
    return " ".join(merged.split())


def extract_reference_strings_from_blocks(
    blocks: Sequence[VisualBlock | str],
    segmentation: dict[str, Any] | None,
    skip_running_headers: bool = True,
) -> list[dict[str, Any]]:
    """Slice visual blocks using segmentation indices and merge wrapped reference continuations."""
    if not blocks or not isinstance(segmentation, dict):
        return []

    start = segmentation.get("start")
    end = segmentation.get("end")
    ref_starts = segmentation.get("ref_starts")
    if start is None or end is None or not isinstance(ref_starts, list):
        return []
    if (
        not isinstance(start, int)
        or isinstance(start, bool)
        or not isinstance(end, int)
        or isinstance(end, bool)
        or start > end
    ):
        return []

    by_index: dict[int, str] = {}
    page_by_index: dict[int, int] = {}
    ordered_indices: list[int] = []
    for pos, blk in enumerate(blocks):
        if isinstance(blk, VisualBlock):
            by_index[blk.index] = blk.text
            page_by_index[blk.index] = blk.page
            ordered_indices.append(blk.index)
        else:
            by_index[pos] = str(blk)
            ordered_indices.append(pos)

    if not by_index:
        return []

    next_index_map: dict[int, int] = {}
    for pos_i in range(len(ordered_indices) - 1):
        next_index_map[ordered_indices[pos_i]] = ordered_indices[pos_i + 1]

    min_idx = min(by_index)
    max_idx = max(by_index)
    clamped_start = max(min_idx, start)
    clamped_end = min(max_idx, end)
    if clamped_start > clamped_end:
        return []

    valid_starts = sorted(
        {
            idx
            for idx in ref_starts
            if isinstance(idx, int)
            and not isinstance(idx, bool)
            and clamped_start <= idx <= clamped_end
            and idx in by_index
        }
    )
    if not valid_starts:
        return []

    extracted: list[dict[str, Any]] = []
    for ref_i, rs in enumerate(valid_starts):
        re_end = (valid_starts[ref_i + 1] - 1) if (ref_i + 1 < len(valid_starts)) else clamped_end
        pieces: list[str] = []
        last_used_block = rs
        prev_kept_page: int | None = None
        for b_idx in range(rs, re_end + 1):
            raw_piece = by_index.get(b_idx)
            if raw_piece is None:
                continue
            intra_lines = [line.strip() for line in raw_piece.splitlines() if line.strip()]
            if not intra_lines:
                continue
            piece = _merge_wrapped_lines(intra_lines)
            if not piece:
                continue

            # Never drop the starting block of a reference; filter headers only in continuations.
            if skip_running_headers and b_idx > rs and is_running_header(piece):
                prev_dangling = bool(pieces and _DANGLING_RANGE_OR_LOCATOR_RE.search(pieces[-1]))
                strictly_mid_page = False
                if b_idx in page_by_index and prev_kept_page is not None:
                    curr_page = page_by_index[b_idx]
                    nxt_idx = next_index_map.get(b_idx)
                    nxt_page = page_by_index.get(nxt_idx) if nxt_idx is not None else None
                    if curr_page == prev_kept_page and nxt_page == curr_page:
                        strictly_mid_page = True
                if not prev_dangling and not strictly_mid_page:
                    continue

            pieces.append(piece)
            last_used_block = b_idx
            if b_idx in page_by_index:
                prev_kept_page = page_by_index[b_idx]

        if not pieces:
            continue

        merged = _merge_wrapped_lines(pieces)
        if merged:
            extracted.append(
                {
                    "ref_index": len(extracted),
                    "block_start": rs,
                    "block_end": last_used_block,
                    "raw_citation": merged,
                }
            )

    return extracted


def _apply_conservative_split(chunks: list[str], pattern: re.Pattern[str], min_len: int = 20) -> list[str]:
    result: list[str] = []
    for chunk in chunks:
        parts = [p.strip() for p in pattern.split(chunk) if p.strip()]
        if len(parts) > 1 and all(len(p) >= min_len for p in parts):
            result.extend(parts)
        else:
            result.append(chunk)
    return result


def _split_inline_bracket(chunks: list[str], min_len: int = 25) -> list[str]:
    result: list[str] = []
    for chunk in chunks:
        cut_positions: list[int] = []
        last_cut = 0
        for match in _INLINE_BRACKET_SPLIT_RE.finditer(chunk):
            left = chunk[last_cut : match.start()].strip()
            if len(left) < min_len:
                continue
            if _ARCHIVAL_BRACKET_RE.search(left):
                continue
            if not _CITATION_MARKER_RE.search(left):
                continue
            cut_positions.append(match.end())
            last_cut = match.end()
        if not cut_positions:
            result.append(chunk)
            continue
        parts: list[str] = []
        prev = 0
        for pos in cut_positions:
            part = chunk[prev:pos].strip()
            if part:
                parts.append(part)
            prev = pos
        tail = chunk[prev:].strip()
        if tail:
            parts.append(tail)
        if len(parts) > 1 and all(len(p) >= min_len for p in parts):
            result.extend(parts)
        else:
            result.append(chunk)
    return result


def _is_excluded_following_word(tail: str, excluded: frozenset[str]) -> bool:
    stripped = tail.lstrip()
    if not stripped:
        return False
    first = stripped.split()[0].rstrip(",;:)]}\"'").casefold()
    return first in excluded or first.rstrip(".") in excluded


def _split_sequential_dot_numbered(chunk: str, min_len: int = 20) -> list[str]:
    lead = _LEADING_NUM_RE.match(chunk)
    if not lead:
        return [chunk]
    expected_next = int(lead.group(1)) + 1
    split_positions: list[int] = []
    last_cut = 0
    for match in _INLINE_DOT_NUM_RE.finditer(chunk):
        num = int(match.group(1))
        if num != expected_next or match.start() - last_cut < min_len:
            continue
        before = chunk[: match.start(1)].rstrip()
        if before:
            prev_token = before.split()[-1].lstrip(",;([{\"'/").casefold()
            if prev_token in _LOCATOR_ABBREVS:
                continue
        after = chunk[match.end() :]
        if _is_excluded_following_word(after, _EDITION_OR_MONTH_WORDS):
            continue
        split_positions.append(match.start(1))
        last_cut = match.start(1)
        expected_next += 1
    if not split_positions:
        return [chunk]

    parts: list[str] = []
    prev = 0
    for pos in split_positions:
        parts.append(chunk[prev:pos].strip())
        prev = pos
    parts.append(chunk[prev:].strip())
    if all(len(p) >= min_len for p in parts):
        return parts
    return [chunk]


def _apply_boundary_split(
    chunks: list[str],
    pattern: re.Pattern[str],
    min_len: int = 20,
) -> list[str]:
    result: list[str] = []
    for chunk in chunks:
        cut_positions: list[int] = []
        for match in pattern.finditer(chunk):
            after = chunk[match.end() :]
            marker_match = re.match(r"^(?:\[\d{1,3}\]|\d{1,3}\.)\s+(.*)$", after, re.DOTALL)
            if marker_match:
                rest = marker_match.group(1)
                if _is_excluded_following_word(rest, _POST_URL_EXCLUDED_WORDS) or _is_excluded_following_word(
                    rest, _EDITION_OR_MONTH_WORDS
                ):
                    continue
            cut_positions.append(match.end())
        if not cut_positions:
            result.append(chunk)
            continue
        parts: list[str] = []
        prev = 0
        for pos in cut_positions:
            part = chunk[prev:pos].strip()
            if part:
                parts.append(part)
            prev = pos
        tail = chunk[prev:].strip()
        if tail:
            parts.append(tail)
        if len(parts) > 1 and all(len(p) >= min_len for p in parts):
            result.extend(parts)
        else:
            result.append(chunk)
    return result


def presplit_merged_reference(raw_citation: str) -> list[str]:
    """Conservatively split concatenated multi-reference strings while preserving single citations."""
    if not raw_citation or not raw_citation.strip():
        return []

    original = raw_citation.strip()
    chunks = [original]
    chunks = _apply_conservative_split(chunks, _NEWLINE_NUMBERED_SPLIT_RE, min_len=20)
    chunks = _apply_boundary_split(chunks, _DOI_OR_URL_NUMBERED_BOUNDARY_RE, min_len=20)
    chunks = _split_inline_bracket(chunks, min_len=25)

    final_chunks: list[str] = []
    for chunk in chunks:
        final_chunks.extend(_split_sequential_dot_numbered(chunk, min_len=20))

    cleaned = [" ".join(c.split()) for c in final_chunks if c.strip()]
    return cleaned if cleaned else [" ".join(original.split())]
