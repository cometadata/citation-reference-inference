"""Exact prompts, JSON schemas, Qwen3 chat formatting, length sorting, and JSON validators."""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Sequence, TypeVar

T = TypeVar("T")
R = TypeVar("R")

PUBLICATION_TYPES: tuple[str, ...] = (
    "journal",
    "book",
    "chapter",
    "confproc",
    "preprint",
    "web",
    "data",
    "other",
)

CITATION_FIELDS: tuple[str, ...] = (
    "authors",
    "collab",
    "article_title",
    "source",
    "year",
    "volume",
    "issue",
    "fpage",
    "lpage",
    "doi",
    "pmid",
    "publication_type",
)

CITATION_SYSTEM_PROMPT = """You are a scholarly citation parser. Given a raw bibliographic citation string (in any language or script), extract its structured fields as a single valid JSON object with keys:
- "authors": list of {"surname": str, "given_names": str} (human authors only, omit "et al.", "dkk.", etc.; for mononyms use {"surname": name, "given_names": ""})
- "collab": institutional/group author string or null
- "article_title": article, preprint, or chapter title string (no trailing period), or null for standalone books/reports (put standalone book/report title in "source")
- "source": journal, standalone book, proceedings, or website/preprint server name, or null
- "year": 4-digit year string or null
- "volume": string or null
- "issue": string or null
- "fpage": first page or electronic locator string or null
- "lpage": last page string or null
- "doi": bare DOI starting with "10." or null
- "pmid": numeric PubMed ID string or null
- "publication_type": one of "journal", "book", "chapter", "confproc", "preprint", "web", "data", "other"

Respond with ONLY the JSON object (no markdown fences, no commentary)."""

SEGMENTATION_SYSTEM_PROMPT = """You are a scholarly reference section detector and segmenter. Given numbered PyMuPDF visual text blocks [0] ..., [1] ... from the back 65% of an academic article (in any language), identify the bibliographic references and output ONLY compact JSON:
{"start": <int or null>, "end": <int or null>, "ref_starts": [<sorted ints>]}
- "start" and "end": inclusive block index range [start, end] of the bibliographic references (excluding section headers, running headers/page numbers, trailing author biographies, funding/ethics statements, appendices, or author guidelines).
- "ref_starts": sorted list of block indices where each individual reference begins (merging consecutive wrapped or multi-column blocks between two ref_starts into a single verbatim reference string, and skipping running headers/page numbers).
- If no bibliographic references exist, output {"start": null, "end": null, "ref_starts": []}.

Respond with ONLY the compact JSON object (no markdown fences, no commentary)."""

SEGMENTATION_PROMPT_VARIANTS: dict[str, str] = {
    "default": SEGMENTATION_SYSTEM_PROMPT,
    "concise": (
        "Given numbered PyMuPDF visual text blocks [0] ..., [1] ... from the back 65% of an academic article "
        'in any language, output ONLY compact JSON {"start": <int or null>, "end": <int or null>, '
        '"ref_starts": [<sorted ints>]} giving the inclusive block span [start, end] of bibliographic '
        "references (excluding section headers, running headers/page numbers, author bios, funding/ethics "
        "statements, appendices, and author guidelines) and the sorted block indices where each reference "
        'starts, or {"start": null, "end": null, "ref_starts": []} if none exist.'
    ),
    "strict": (
        "Locate and segment the bibliographic reference list from numbered PyMuPDF text blocks [0] ..., [1] ... "
        "extracted from the back 65% of a multilingual academic PDF.\n"
        'Return ONLY one compact JSON object with keys "start", "end", and "ref_starts":\n'
        '1. "start" and "end" are inclusive integer block indices covering only reference entries. '
        "Exclude section headings, running page headers/numbers, trailing biographies, funding or ethics "
        "declarations, appendices, and author instructions.\n"
        '2. "ref_starts" is a strictly ascending list of integer block indices marking the first block of '
        "each individual reference; wrapped continuation blocks belong to the preceding reference start.\n"
        '3. When no bibliographic reference section is present, return {"start": null, "end": null, "ref_starts": []}.\n'
        "Output raw JSON only with no markdown fences or explanation."
    ),
}

# Preserve exact property order from fine-tuning targets so guided-JSON FSMs
# stay in-distribution with model weights.
CITATION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "authors": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "surname": {"type": "string"},
                    "given_names": {"type": "string"},
                },
                "required": ["surname", "given_names"],
                "additionalProperties": False,
            },
        },
        "collab": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "article_title": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "source": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "year": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "volume": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "issue": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "fpage": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "lpage": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "doi": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "pmid": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "publication_type": {"type": "string", "enum": list(PUBLICATION_TYPES)},
    },
    "required": list(CITATION_FIELDS),
    "additionalProperties": False,
}

SEGMENTATION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "start": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "end": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "ref_starts": {
            "type": "array",
            "items": {"type": "integer"},
        },
    },
    "required": ["start", "end", "ref_starts"],
    "additionalProperties": False,
}

_THINK_BLOCK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def get_segmentation_system_prompt(variant: str = "default") -> str:
    """Return the segmentation system prompt for the requested variant."""
    if variant not in SEGMENTATION_PROMPT_VARIANTS:
        valid = ", ".join(sorted(SEGMENTATION_PROMPT_VARIANTS))
        raise ValueError(f"Unknown segmentation prompt variant {variant!r}; expected one of: {valid}")
    return SEGMENTATION_PROMPT_VARIANTS[variant]


def format_qwen3_chat_prompt(
    system_prompt: str,
    user_content: str,
    tokenizer: Any | None = None,
) -> str:
    """Format a Qwen3 non-thinking chat prompt matching chat_template.jinja."""
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            rendered = tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if isinstance(rendered, str):
                return rendered
        except TypeError:
            pass
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_content}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def format_citation_prompt(raw_citation: str, tokenizer: Any | None = None) -> str:
    """Format a Stage 2 citation parsing prompt."""
    return format_qwen3_chat_prompt(CITATION_SYSTEM_PROMPT, raw_citation, tokenizer=tokenizer)


def format_segmentation_prompt(
    blocks_text: str,
    tokenizer: Any | None = None,
    prompt_variant: str = "default",
) -> str:
    """Format a Stage 1 reference segmentation prompt."""
    return format_qwen3_chat_prompt(
        get_segmentation_system_prompt(prompt_variant),
        blocks_text,
        tokenizer=tokenizer,
    )


def length_sort_items(
    items: Sequence[T],
    key_fn: Callable[[T], int] = len,  # type: ignore[assignment]
    *,
    descending: bool = True,
) -> tuple[list[T], list[int]]:
    """Sort items by length key and return (sorted_items, inv_perm).

    inv_perm[i] gives the index in sorted_items where original items[i] was placed,
    so unsort_items(results, inv_perm) restores original order in O(N).
    """
    n = len(items)
    order = sorted(range(n), key=lambda idx: (key_fn(items[idx]), idx), reverse=descending)
    sorted_items = [items[idx] for idx in order]
    inv_perm = [0] * n
    for sorted_pos, orig_idx in enumerate(order):
        inv_perm[orig_idx] = sorted_pos
    return sorted_items, inv_perm


def unsort_items(results: Sequence[R], inv_perm: Sequence[int]) -> list[R]:
    """Restore results produced in sorted order back to original input order."""
    n = len(inv_perm)
    if len(results) != n:
        raise ValueError(f"results has {len(results)} items, expected {n}")
    return [results[pos] for pos in inv_perm]


def validate_json_schema_value(
    instance: Any,
    schema: dict[str, Any],
    path: str = "$",
) -> list[str]:
    """Validate a Python value against the JSON Schema subset used by citation and segmentation schemas."""
    errors: list[str] = []
    if "anyOf" in schema:
        for branch in schema["anyOf"]:
            if not validate_json_schema_value(instance, branch, path):
                return []
        errors.append(f"{path}: value {instance!r} did not match anyOf branches")
        return errors

    expected_type = schema.get("type")
    if expected_type == "null":
        if instance is not None:
            errors.append(f"{path}: expected null, got {type(instance).__name__}")
        return errors
    if expected_type == "string":
        if not isinstance(instance, str):
            errors.append(f"{path}: expected string, got {type(instance).__name__}")
            return errors
        if "enum" in schema and instance not in schema["enum"]:
            errors.append(f"{path}: value {instance!r} not in enum {schema['enum']}")
        return errors
    if expected_type == "integer":
        if not isinstance(instance, int) or isinstance(instance, bool):
            errors.append(f"{path}: expected integer, got {type(instance).__name__}")
            return errors
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: {instance} < minimum {schema['minimum']}")
        return errors
    if expected_type == "array":
        if not isinstance(instance, list):
            errors.append(f"{path}: expected array, got {type(instance).__name__}")
            return errors
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(instance):
                errors.extend(validate_json_schema_value(item, item_schema, f"{path}[{idx}]"))
        return errors
    if expected_type == "object":
        if not isinstance(instance, dict):
            errors.append(f"{path}: expected object, got {type(instance).__name__}")
            return errors
        props = schema.get("properties", {})
        for req_key in schema.get("required", []):
            if req_key not in instance:
                errors.append(f"{path}: missing required key {req_key!r}")
        if schema.get("additionalProperties") is False:
            extra = set(instance.keys()) - set(props.keys())
            if extra:
                errors.append(f"{path}: unexpected keys {sorted(extra)}")
        for key, val in instance.items():
            if key in props:
                errors.extend(validate_json_schema_value(val, props[key], f"{path}.{key}"))
        return errors
    return errors


def _decode_json_object(raw_text: str) -> tuple[dict[str, Any] | None, list[str]]:
    if not raw_text or not raw_text.strip():
        return None, ["empty model output"]

    cleaned = raw_text.strip()
    try:
        parsed = json.loads(cleaned)
    except (json.JSONDecodeError, TypeError, ValueError):
        stripped = _THINK_BLOCK_RE.sub("", cleaned).strip()
        fence_match = _CODE_FENCE_RE.match(stripped)
        if fence_match:
            stripped = fence_match.group(1).strip()
        try:
            parsed = json.loads(stripped)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            return None, [f"invalid JSON: {exc}"]

    if not isinstance(parsed, dict):
        return None, [f"expected JSON object, got {type(parsed).__name__}"]
    return parsed, []


def parse_citation_json(raw_text: str) -> tuple[dict[str, Any] | None, bool, list[str]]:
    """Parse and validate a Stage 2 JATS citation JSON response."""
    parsed, decode_errors = _decode_json_object(raw_text)
    if parsed is None:
        return None, False, decode_errors

    errors = validate_json_schema_value(parsed, CITATION_JSON_SCHEMA)
    return parsed, len(errors) == 0, errors


def parse_segmentation_json(
    raw_text: str,
    num_blocks: int | None = None,
) -> tuple[dict[str, Any] | None, bool, list[str]]:
    """Parse and validate a Stage 1 segmentation JSON response, checking and clamping bounds."""
    parsed, decode_errors = _decode_json_object(raw_text)
    if parsed is None:
        return None, False, decode_errors

    errors = validate_json_schema_value(parsed, SEGMENTATION_JSON_SCHEMA)
    if errors:
        return parsed, False, errors

    start = parsed["start"]
    end = parsed["end"]
    ref_starts: list[int] = list(parsed["ref_starts"])

    if start is None and end is None:
        if ref_starts:
            errors.append("ref_starts must be empty when start and end are null")
            return {"start": None, "end": None, "ref_starts": []}, False, errors
        return {"start": None, "end": None, "ref_starts": []}, True, []

    if start is None or end is None:
        errors.append("start and end must either both be null or both be integers")
        return parsed, False, errors

    if (
        not isinstance(start, int)
        or isinstance(start, bool)
        or not isinstance(end, int)
        or isinstance(end, bool)
    ):
        errors.append("start and end must be integers")
        return parsed, False, errors

    lo, hi = start, end
    if start > end:
        errors.append(f"start ({start}) must be <= end ({end})")
        lo, hi = end, start

    if hi < 0:
        errors.append(f"span [{lo}, {hi}] is completely negative")
        return {"start": None, "end": None, "ref_starts": []}, False, errors

    if num_blocks is not None:
        if num_blocks <= 0:
            errors.append("non-null reference span predicted for 0-block document")
            return {"start": None, "end": None, "ref_starts": []}, False, errors
        max_idx = num_blocks - 1
        if lo > max_idx:
            errors.append(f"span [{lo}, {hi}] exceeds max block index ({max_idx})")
            return {"start": None, "end": None, "ref_starts": []}, False, errors

    clamped_start = lo
    clamped_end = hi
    if clamped_start < 0:
        errors.append(f"start ({start}) must be >= 0")
        clamped_start = 0
    if num_blocks is not None:
        max_idx = num_blocks - 1
        if clamped_end > max_idx:
            errors.append(f"end ({end}) exceeds max block index ({max_idx})")
            clamped_end = max_idx

    prev_idx = -1
    for idx in ref_starts:
        if idx < 0:
            errors.append(f"ref_starts contains negative index {idx}")
        elif idx <= prev_idx:
            errors.append(f"ref_starts is not strictly ascending at index {idx}")
        if idx < clamped_start or idx > clamped_end:
            errors.append(f"ref_starts index {idx} outside [{clamped_start}, {clamped_end}]")
        prev_idx = idx

    normalized_starts = sorted({idx for idx in ref_starts if clamped_start <= idx <= clamped_end})
    if not normalized_starts:
        errors.append("ref_starts must contain at least one index within [start, end]")

    normalized = {
        "start": clamped_start,
        "end": clamped_end,
        "ref_starts": normalized_starts,
    }
    return normalized, len(errors) == 0, errors
