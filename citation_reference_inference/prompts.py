"""Exact prompts, JSON schemas, Qwen3 chat formatting, length sorting, and JSON validators."""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Mapping, Sequence, TypeVar

try:
    import orjson as _orjson  # type: ignore
except ImportError:
    _orjson = None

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

_MISSING = object()
_PUBLICATION_TYPES_SET: frozenset[str] = frozenset(PUBLICATION_TYPES)
_CITATION_NULLABLE_STR_KEYS: tuple[str, ...] = (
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
)
_QWEN3_CHAT_TAIL = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
_CHAT_TEMPLATE_PARITY_PROBES: tuple[str, ...] = (
    "Coffey Amanda (1999) The Ethnographic Self.",
    "\n\n  [1] Leading newlines and spaces",
    "   \t\nTabbed leading whitespace",
)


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


def format_qwen3_chat_prompts_batch(
    system_prompt: str,
    user_contents: Sequence[str],
    tokenizer: Any | None = None,
) -> list[str]:
    """Format a batch of Qwen3 non-thinking chat prompts with minimal template overhead."""
    if not user_contents:
        return []
    head = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n"
    tail = _QWEN3_CHAT_TAIL
    if tokenizer is None or not hasattr(tokenizer, "apply_chat_template"):
        return [f"{head}{u}{tail}" for u in user_contents]

    first = format_qwen3_chat_prompt(system_prompt, user_contents[0], tokenizer=tokenizer)
    if len(user_contents) == 1:
        return [first]
    if first == f"{head}{user_contents[0]}{tail}":
        return [first, *(f"{head}{u}{tail}" for u in user_contents[1:])]
    return [
        first,
        *(format_qwen3_chat_prompt(system_prompt, u, tokenizer=tokenizer) for u in user_contents[1:]),
    ]


def _extract_token_ids(raw: Any) -> list[int]:
    """Extract a flat list of integer token IDs from tokenizer outputs."""
    if isinstance(raw, Mapping):
        if "input_ids" not in raw:
            raise TypeError(f"Mapping tokenizer output missing 'input_ids': {list(raw.keys())}")
        raw = raw["input_ids"]
    elif hasattr(raw, "input_ids"):
        raw = getattr(raw, "input_ids")
    elif hasattr(raw, "ids") and not isinstance(raw, (list, tuple, str, bytes)):
        raw = getattr(raw, "ids")

    if hasattr(raw, "tolist") and callable(raw.tolist):
        raw = raw.tolist()

    if isinstance(raw, (list, tuple)):
        if len(raw) == 1 and isinstance(raw[0], (list, tuple)):
            raw = raw[0]
        out: list[int] = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, int):
                raise TypeError(f"Expected int token ID, got {type(item).__name__}")
            out.append(int(item))
        return out

    raise TypeError(f"Unsupported token IDs container: {type(raw).__name__}")


class CompiledChatTemplate:
    """Pre-tokenized Qwen3 chat template with verified lossless BPE boundary splicing.

    Splits the static prefix before the user-turn newline (`<|im_start|>user`) and
    encodes `"\\n" + u` per item so Qwen3 BPE merges between the turn newline and
    leading whitespace or newlines in `u` match `apply_chat_template` bit-for-bit.
    """

    def __init__(self, tokenizer: Any, system_prompt: str) -> None:
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt
        self.prefix_no_nl = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user"
        self.suffix = _QWEN3_CHAT_TAIL
        self.prefix_ids: list[int] = []
        self.suffix_ids: list[int] = []
        self.use_fast_splice: bool = False
        self._compile_and_verify()

    def _encode_single(self, text: str) -> list[int]:
        if hasattr(self.tokenizer, "encode"):
            try:
                return _extract_token_ids(self.tokenizer.encode(text, add_special_tokens=False))
            except TypeError:
                return _extract_token_ids(self.tokenizer.encode(text))
        if callable(self.tokenizer):
            return _extract_token_ids(self.tokenizer(text, add_special_tokens=False))
        raise TypeError(
            f"Tokenizer {type(self.tokenizer).__name__} supports neither encode() nor __call__()"
        )

    def _encode_texts_no_special(self, texts: list[str]) -> list[list[int]]:
        if callable(self.tokenizer):
            try:
                batch = self.tokenizer(
                    texts,
                    add_special_tokens=False,
                    return_attention_mask=False,
                )
                if isinstance(batch, Mapping) and "input_ids" in batch:
                    raw_ids = batch["input_ids"]
                elif hasattr(batch, "input_ids"):
                    raw_ids = getattr(batch, "input_ids")
                else:
                    raw_ids = batch
                if isinstance(raw_ids, (list, tuple)) and len(raw_ids) == len(texts):
                    return [_extract_token_ids(row) for row in raw_ids]
            except TypeError:
                pass
        return [self._encode_single(text) for text in texts]

    def _apply_template_ids(self, user_content: str) -> list[int]:
        raw = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_content},
            ],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return _extract_token_ids(raw)

    def _compile_and_verify(self) -> None:
        if not hasattr(self.tokenizer, "apply_chat_template"):
            return
        try:
            prefix_ids = self._encode_single(self.prefix_no_nl)
            suffix_ids = self._encode_single(self.suffix)
            probe_mids = self._encode_texts_no_special(
                [f"\n{probe}" for probe in _CHAT_TEMPLATE_PARITY_PROBES]
            )
            for probe, mid_ids in zip(_CHAT_TEMPLATE_PARITY_PROBES, probe_mids):
                ref_ids = self._apply_template_ids(probe)
                if prefix_ids + mid_ids + suffix_ids != ref_ids:
                    return
        except Exception:
            return

        self.prefix_ids = prefix_ids
        self.suffix_ids = suffix_ids
        self.use_fast_splice = True

    def _encode_fallback_item(self, user_content: str) -> list[int]:
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return self._apply_template_ids(user_content)
            except TypeError:
                pass
        rendered = format_qwen3_chat_prompt(
            self.system_prompt,
            user_content,
            tokenizer=self.tokenizer,
        )
        return self._encode_single(rendered)

    def encode_batch(
        self,
        user_contents: Sequence[str],
        chunk_size: int = 4096,
    ) -> list[list[int]]:
        """Encode user turns into full chat prompt token ID lists."""
        if not user_contents:
            return []
        if not self.use_fast_splice:
            return [self._encode_fallback_item(u) for u in user_contents]

        step = max(1, int(chunk_size))
        prefix_ids = self.prefix_ids
        suffix_ids = self.suffix_ids
        results: list[list[int]] = []
        total = len(user_contents)
        for start in range(0, total, step):
            chunk = user_contents[start : start + step]
            prefixed = [f"\n{u}" for u in chunk]
            mids = self._encode_texts_no_special(prefixed)
            results.extend(prefix_ids + mid + suffix_ids for mid in mids)
        return results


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


def _is_valid_citation_dict(instance: Any) -> bool:
    """Fast O(1) pigeonhole validator for CITATION_JSON_SCHEMA."""
    if type(instance) is not dict or len(instance) != 12:
        return False
    authors = instance.get("authors", _MISSING)
    if type(authors) is not list:
        return False
    for author in authors:
        if type(author) is not dict or len(author) != 2:
            return False
        if (
            type(author.get("surname")) is not str
            or type(author.get("given_names")) is not str
        ):
            return False
    for key in _CITATION_NULLABLE_STR_KEYS:
        val = instance.get(key, _MISSING)
        if val is not None and type(val) is not str:
            return False
    pub_type = instance.get("publication_type", _MISSING)
    if type(pub_type) is not str or pub_type not in _PUBLICATION_TYPES_SET:
        return False
    return True


def _is_valid_segmentation_dict(instance: Any) -> bool:
    """Fast O(1) pigeonhole validator for SEGMENTATION_JSON_SCHEMA."""
    if type(instance) is not dict or len(instance) != 3:
        return False
    start = instance.get("start", _MISSING)
    if start is not None and type(start) is not int:
        return False
    end = instance.get("end", _MISSING)
    if end is not None and type(end) is not int:
        return False
    ref_starts = instance.get("ref_starts", _MISSING)
    if type(ref_starts) is not list:
        return False
    for idx in ref_starts:
        if type(idx) is not int:
            return False
    return True


def validate_json_schema_value(
    instance: Any,
    schema: dict[str, Any],
    path: str = "$",
) -> list[str]:
    """Validate a Python value against the JSON Schema subset used by citation and segmentation schemas."""
    if path == "$":
        if schema is CITATION_JSON_SCHEMA and _is_valid_citation_dict(instance):
            return []
        if schema is SEGMENTATION_JSON_SCHEMA and _is_valid_segmentation_dict(instance):
            return []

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
    parsed: Any = None
    decoded = False
    if _orjson is not None:
        try:
            parsed = _orjson.loads(cleaned)
            decoded = True
        except (TypeError, ValueError):
            pass

    if not decoded:
        try:
            parsed = json.loads(cleaned)
            decoded = True
        except (json.JSONDecodeError, TypeError, ValueError):
            stripped = _THINK_BLOCK_RE.sub("", cleaned).strip()
            fence_match = _CODE_FENCE_RE.match(stripped)
            if fence_match:
                stripped = fence_match.group(1).strip()
            if _orjson is not None:
                try:
                    parsed = _orjson.loads(stripped)
                    decoded = True
                except (TypeError, ValueError):
                    pass
            if not decoded:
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
