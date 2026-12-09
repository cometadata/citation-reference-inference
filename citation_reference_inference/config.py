"""Validated pipeline and stage configuration with YAML loading and stdlib fallback."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping

DEFAULT_SEGMENTATION_MODEL = "cometadata/reference-segmentation-qwen3-4b"
DEFAULT_CITATION_MODEL = "cometadata/citation-parsing-qwen3-4b-multilingual"

_VALID_STAGES = frozenset({"segmentation", "citation"})
_VALID_PRECISIONS = frozenset({"auto", "fp8", "bf16"})
_VALID_QUANTIZATIONS = frozenset({"auto", "fp8", "none", "bf16"})
_VALID_KV_DTYPES = frozenset({"auto", "fp8", "bf16"})
_VALID_TUNING_PROFILES = frozenset({"standard", "throughput"})
_VALID_BLOCK_SIZES = frozenset({8, 16, 32, 64})
_VALID_SPECULATIVE_METHODS = frozenset({"suffix", "ngram"})
_VALID_BACKENDS = frozenset({"offline", "server"})
_VALID_PROMPT_VARIANTS = frozenset({"default", "concise", "strict"})

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)$")


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def _split_top_level(text: str, delimiter: str = ",") -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth_sq = 0
    depth_curly = 0
    in_single = False
    in_double = False
    escaped = False
    for ch in text:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_double:
            buf.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
            continue
        if not in_single and not in_double:
            if ch == "[":
                depth_sq += 1
            elif ch == "]":
                depth_sq -= 1
            elif ch == "{":
                depth_curly += 1
            elif ch == "}":
                depth_curly -= 1
            elif ch == delimiter and depth_sq == 0 and depth_curly == 0:
                parts.append("".join(buf).strip())
                buf = []
                continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _try_split_mapping_entry(content: str) -> tuple[str, str] | None:
    if not content or content[0] in ("[", "{"):
        return None
    in_single = False
    in_double = False
    escaped = False
    depth_sq = 0
    depth_curly = 0
    n = len(content)
    for idx, ch in enumerate(content):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch == "[":
                depth_sq += 1
            elif ch == "]":
                depth_sq -= 1
            elif ch == "{":
                depth_curly += 1
            elif ch == "}":
                depth_curly -= 1
            elif ch == ":" and depth_sq == 0 and depth_curly == 0:
                if idx == n - 1 or content[idx + 1].isspace():
                    key = content[:idx].strip().strip("\"'")
                    val = content[idx + 1 :].strip()
                    if key:
                        return key, val
                    return None
    return None


def _split_mapping_entry(content: str) -> tuple[str, str]:
    parsed = _try_split_mapping_entry(content)
    if parsed is not None:
        return parsed
    raise ValueError(f"Invalid YAML mapping line: {content!r}")


def _parse_yaml_scalar(raw: str) -> Any:
    val = raw.strip()
    if not val:
        return None
    if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return val[1:-1]
    if len(val) >= 2 and val[0] == "'" and val[-1] == "'":
        return val[1:-1].replace("''", "'")
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(item) for item in _split_top_level(inner)]
    if val.startswith("{") and val.endswith("}"):
        inner = val[1:-1].strip()
        if not inner:
            return {}
        out: dict[str, Any] = {}
        for entry in _split_top_level(inner):
            k, v = _split_mapping_entry(entry)
            out[k] = _parse_yaml_scalar(v)
        return out

    lower = val.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower in ("null", "~"):
        return None
    if _INT_RE.match(val):
        return int(val)
    if _FLOAT_RE.match(val):
        return float(val)
    return val


def _attach_mapping_entry(
    target_dict: dict[str, Any],
    key: str,
    val_raw: str,
    key_indent: int,
    idx: int,
    entries: list[tuple[int, str]],
    stack: list[tuple[int, Any, bool]],
) -> None:
    if val_raw:
        target_dict[key] = _parse_yaml_scalar(val_raw)
        return
    if idx + 1 < len(entries):
        next_indent, next_content = entries[idx + 1]
        next_is_seq = next_content == "-" or next_content.startswith("- ")
        if next_indent > key_indent:
            child: Any = [] if next_is_seq else {}
            target_dict[key] = child
            stack.append((key_indent, child, False))
            return
        if next_indent == key_indent and next_is_seq:
            child_list: list[Any] = []
            target_dict[key] = child_list
            stack.append((key_indent, child_list, True))
            return
    target_dict[key] = None


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Parse a clean YAML subset without requiring PyYAML."""
    entries: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        stripped = cleaned.lstrip(" ")
        if "\t" in cleaned[: len(cleaned) - len(stripped)]:
            raise ValueError(f"Tabs are not supported for YAML indentation: {raw_line!r}")
        if stripped in ("---", "..."):
            continue
        indent = len(cleaned) - len(stripped)
        entries.append((indent, stripped))

    root: dict[str, Any] = {}
    stack: list[tuple[int, Any, bool]] = [(-1, root, False)]

    for idx, (indent, content) in enumerate(entries):
        is_seq_item = content == "-" or content.startswith("- ")
        while len(stack) > 1:
            top_indent, _top_container, allow_same_seq = stack[-1]
            if indent < top_indent:
                stack.pop()
            elif indent == top_indent:
                if allow_same_seq and is_seq_item:
                    break
                stack.pop()
            else:
                break

        container = stack[-1][1]
        if is_seq_item:
            if not isinstance(container, list):
                raise ValueError(f"Unexpected YAML sequence item outside list: {content!r}")
            after_dash = content[1:]
            item_raw = after_dash.strip()
            if not item_raw:
                next_is_map = (
                    idx + 1 < len(entries)
                    and entries[idx + 1][0] > indent
                    and not (entries[idx + 1][1] == "-" or entries[idx + 1][1].startswith("- "))
                )
                child: Any = {} if next_is_map else []
                container.append(child)
                stack.append((indent, child, False))
            else:
                mapping_pair = _try_split_mapping_entry(item_raw)
                if mapping_pair is not None:
                    spaces_after_dash = len(after_dash) - len(after_dash.lstrip(" "))
                    item_key_indent = indent + 1 + spaces_after_dash
                    child_dict: dict[str, Any] = {}
                    container.append(child_dict)
                    stack.append((item_key_indent - 1, child_dict, False))
                    m_key, m_val = mapping_pair
                    _attach_mapping_entry(
                        child_dict,
                        m_key,
                        m_val,
                        item_key_indent,
                        idx,
                        entries,
                        stack,
                    )
                else:
                    container.append(_parse_yaml_scalar(item_raw))
            continue

        if not isinstance(container, dict):
            raise ValueError(f"Unexpected YAML mapping entry inside list: {content!r}")

        key, val_raw = _split_mapping_entry(content)
        _attach_mapping_entry(container, key, val_raw, indent, idx, entries, stack)

    return root


def parse_yaml_text(text: str, *, force_fallback: bool = False) -> dict[str, Any]:
    """Parse YAML text into a dictionary using PyYAML when installed, else built-in fallback."""
    if not force_fallback:
        try:
            import yaml  # type: ignore

            loaded = yaml.safe_load(text)
            if loaded is None:
                return {}
            if not isinstance(loaded, dict):
                raise ValueError(f"Expected top-level YAML mapping, got {type(loaded).__name__}")
            return loaded
        except ImportError:
            pass
    return _parse_simple_yaml(text)


def _validate_override_keys(cls: type[Any], overrides: Mapping[str, Any]) -> None:
    valid = {f.name for f in fields(cls)}
    unknown = sorted(set(overrides) - valid)
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} fields: {unknown}")


def _normalize_precision_name(value: str) -> str:
    norm = value.strip().lower()
    if norm == "bfloat16":
        return "bf16"
    return norm


def _require_bool(name: str, value: Any) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}")


def _require_finite_number(name: str, value: Any) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _require_int(name: str, value: Any, *, min_value: int | None = None) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")


@dataclass(frozen=True)
class StageModelConfig:
    """Configuration for a single inference stage (segmentation or citation parsing)."""

    model_id: str
    stage: str
    max_model_len: int
    max_tokens: int
    first_pass_max_tokens: int
    retry_max_tokens: int
    temperature: float = 0.0
    precision: str = "auto"
    quantization: str = "auto"
    kv_cache_dtype: str = "auto"
    enable_prefix_caching: bool = True
    enable_chunked_prefill: bool = True
    length_sort: bool = True
    prompt_variant: str = "default"
    back_fraction: float = 0.65
    gpu_memory_utilization: float | None = None
    max_num_seqs: int | None = None
    max_num_batched_tokens: int | None = None
    tuning_profile: str = "standard"
    block_size: int | None = None
    attention_backend: str | None = None
    async_scheduling: bool | None = None
    speculative_method: str | None = None
    num_speculative_tokens: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        if self.stage not in _VALID_STAGES:
            raise ValueError(f"stage must be one of {sorted(_VALID_STAGES)}, got {self.stage!r}")
        for name in ("max_model_len", "max_tokens", "first_pass_max_tokens", "retry_max_tokens"):
            _require_int(name, getattr(self, name), min_value=1)
        if self.retry_max_tokens < self.first_pass_max_tokens:
            raise ValueError(
                f"retry_max_tokens ({self.retry_max_tokens}) must be >= "
                f"first_pass_max_tokens ({self.first_pass_max_tokens})"
            )
        for name in ("max_tokens", "first_pass_max_tokens", "retry_max_tokens"):
            val = getattr(self, name)
            if val >= self.max_model_len:
                raise ValueError(
                    f"{name} ({val}) must be < max_model_len ({self.max_model_len})"
                )

        temp = _require_finite_number("temperature", self.temperature)
        if temp < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {self.temperature!r}")

        norm_prec = _normalize_precision_name(self.precision)
        if norm_prec not in _VALID_PRECISIONS:
            raise ValueError(
                f"precision must be one of {sorted(_VALID_PRECISIONS)}, got {self.precision!r}"
            )
        object.__setattr__(self, "precision", norm_prec)

        norm_quant = _normalize_precision_name(self.quantization)
        if norm_quant not in _VALID_QUANTIZATIONS:
            raise ValueError(
                f"quantization must be one of {sorted(_VALID_QUANTIZATIONS)}, got {self.quantization!r}"
            )
        object.__setattr__(self, "quantization", norm_quant)

        if not isinstance(self.kv_cache_dtype, str):
            raise ValueError(
                f"kv_cache_dtype must be one of {sorted(_VALID_KV_DTYPES)}, got {self.kv_cache_dtype!r}"
            )
        norm_kv = _normalize_precision_name(self.kv_cache_dtype)
        if norm_kv not in _VALID_KV_DTYPES:
            raise ValueError(
                f"kv_cache_dtype must be one of {sorted(_VALID_KV_DTYPES)}, got {self.kv_cache_dtype!r}"
            )
        object.__setattr__(self, "kv_cache_dtype", norm_kv)

        for bool_name in ("enable_prefix_caching", "enable_chunked_prefill", "length_sort"):
            _require_bool(bool_name, getattr(self, bool_name))

        if self.prompt_variant not in _VALID_PROMPT_VARIANTS:
            raise ValueError(
                f"prompt_variant must be one of {sorted(_VALID_PROMPT_VARIANTS)}, "
                f"got {self.prompt_variant!r}"
            )
        bf = _require_finite_number("back_fraction", self.back_fraction)
        if not (0.0 < bf <= 1.0):
            raise ValueError(f"back_fraction must be in (0.0, 1.0], got {self.back_fraction!r}")
        if self.gpu_memory_utilization is not None:
            gmu = _require_finite_number("gpu_memory_utilization", self.gpu_memory_utilization)
            if not (0.05 <= gmu <= 0.99):
                raise ValueError(
                    f"gpu_memory_utilization must be in [0.05, 0.99], got {self.gpu_memory_utilization!r}"
                )
        if self.max_num_seqs is not None:
            _require_int("max_num_seqs", self.max_num_seqs, min_value=1)
        if self.max_num_batched_tokens is not None:
            _require_int("max_num_batched_tokens", self.max_num_batched_tokens, min_value=1)

        if not isinstance(self.tuning_profile, str):
            raise ValueError(
                f"tuning_profile must be one of {sorted(_VALID_TUNING_PROFILES)}, "
                f"got {self.tuning_profile!r}"
            )
        norm_profile = self.tuning_profile.strip().lower()
        if norm_profile not in _VALID_TUNING_PROFILES:
            raise ValueError(
                f"tuning_profile must be one of {sorted(_VALID_TUNING_PROFILES)}, "
                f"got {self.tuning_profile!r}"
            )
        object.__setattr__(self, "tuning_profile", norm_profile)

        if self.block_size is not None:
            _require_int("block_size", self.block_size, min_value=1)
            if self.block_size not in _VALID_BLOCK_SIZES:
                raise ValueError(
                    f"block_size must be one of {sorted(_VALID_BLOCK_SIZES)}, "
                    f"got {self.block_size!r}"
                )

        if self.attention_backend is not None:
            if not isinstance(self.attention_backend, str):
                raise ValueError(
                    f"attention_backend must be a string or None, got {self.attention_backend!r}"
                )
            stripped_attn = self.attention_backend.strip()
            if not stripped_attn or stripped_attn.lower() in ("auto", "none"):
                object.__setattr__(self, "attention_backend", None)
            else:
                object.__setattr__(self, "attention_backend", stripped_attn.upper())

        if self.async_scheduling is not None:
            _require_bool("async_scheduling", self.async_scheduling)

        if self.speculative_method is not None:
            if not isinstance(self.speculative_method, str):
                raise ValueError(
                    f"speculative_method must be a string or None, got {self.speculative_method!r}"
                )
            norm_spec = self.speculative_method.strip().lower()
            if not norm_spec or norm_spec == "none":
                object.__setattr__(self, "speculative_method", None)
            elif norm_spec not in _VALID_SPECULATIVE_METHODS:
                raise ValueError(
                    f"speculative_method must be one of {sorted(_VALID_SPECULATIVE_METHODS)}, "
                    f"got {self.speculative_method!r}"
                )
            else:
                object.__setattr__(self, "speculative_method", norm_spec)

        if self.num_speculative_tokens is not None:
            _require_int("num_speculative_tokens", self.num_speculative_tokens, min_value=1)
            if self.num_speculative_tokens > 16:
                raise ValueError(
                    f"num_speculative_tokens must be in [1, 16], got {self.num_speculative_tokens!r}"
                )

    def resolve_precision(self) -> str:
        """Resolve effective precision preference ('auto', 'fp8', or 'bf16')."""
        if self.precision != "auto":
            return self.precision
        if self.quantization == "fp8":
            return "fp8"
        if self.quantization in ("none", "bf16"):
            return "bf16"
        return "auto"

    def with_overrides(self, **kwargs: Any) -> StageModelConfig:
        """Return a new validated StageModelConfig with selected fields replaced."""
        filtered = {k: v for k, v in kwargs.items() if v is not None}
        _validate_override_keys(StageModelConfig, filtered)
        return replace(self, **filtered)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, default_stage: str | None = None) -> StageModelConfig:
        raw = dict(data)
        if "stage" not in raw and default_stage is not None:
            raw["stage"] = default_stage
        stage = raw.get("stage", "citation")
        defaults = default_segmentation_config() if stage == "segmentation" else default_citation_config()
        merged = asdict(defaults)
        merged.update(raw)
        _validate_override_keys(cls, merged)
        return cls(**merged)


StageConfig = StageModelConfig


@dataclass(frozen=True)
class MitigationConfig:
    """Scale and edge-case mitigation toggles for production PDF and citation workloads."""

    sliding_window_overlap_blocks: int = 30
    sliding_window_max_tokens: int = 14500
    selective_guided_retry: bool = True
    presplit_merged_refs: bool = False
    skip_running_headers: bool = True

    def __post_init__(self) -> None:
        _require_int("sliding_window_overlap_blocks", self.sliding_window_overlap_blocks, min_value=0)
        _require_int("sliding_window_max_tokens", self.sliding_window_max_tokens, min_value=512)
        for bool_name in ("selective_guided_retry", "presplit_merged_refs", "skip_running_headers"):
            _require_bool(bool_name, getattr(self, bool_name))

    def with_overrides(self, **kwargs: Any) -> MitigationConfig:
        """Return a new validated MitigationConfig with selected fields replaced."""
        filtered = {k: v for k, v in kwargs.items() if v is not None}
        _validate_override_keys(MitigationConfig, filtered)
        return replace(self, **filtered)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MitigationConfig:
        merged = asdict(cls())
        merged.update(data)
        _validate_override_keys(cls, merged)
        return cls(**merged)


@dataclass(frozen=True)
class ExecutionConfig:
    """Runtime execution, checkpointing, and HTTP server client parameters."""

    backend: str = "offline"
    pdf_chunk_size: int = 500
    shard_size: int = 50000
    batch_size: int = 4096
    dual_resident: bool = False
    max_concurrency: int = 64
    request_timeout_s: float = 120.0
    max_retries: int = 3
    resume: bool = True
    write_parquet: bool = False
    seg_base_url: str | None = None
    parse_base_url: str | None = None
    api_key: str | None = None
    pdf_workers: int | None = None
    super_chunk_docs: int = 2500

    def __post_init__(self) -> None:
        if self.backend not in _VALID_BACKENDS:
            raise ValueError(
                f"backend must be one of {sorted(_VALID_BACKENDS)}, got {self.backend!r}"
            )
        _require_int("pdf_chunk_size", self.pdf_chunk_size, min_value=1)
        _require_int("shard_size", self.shard_size, min_value=1)
        _require_int("batch_size", self.batch_size, min_value=1)
        _require_int("max_concurrency", self.max_concurrency, min_value=1)
        timeout = _require_finite_number("request_timeout_s", self.request_timeout_s)
        if timeout <= 0.0:
            raise ValueError(f"request_timeout_s must be > 0, got {self.request_timeout_s!r}")
        _require_int("max_retries", self.max_retries, min_value=0)
        for bool_name in ("dual_resident", "resume", "write_parquet"):
            _require_bool(bool_name, getattr(self, bool_name))
        if self.pdf_workers is not None:
            _require_int("pdf_workers", self.pdf_workers, min_value=1)
        _require_int("super_chunk_docs", self.super_chunk_docs, min_value=1)

    def with_overrides(self, **kwargs: Any) -> ExecutionConfig:
        """Return a new validated ExecutionConfig with selected fields replaced."""
        filtered = {k: v for k, v in kwargs.items() if v is not None}
        _validate_override_keys(ExecutionConfig, filtered)
        return replace(self, **filtered)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecutionConfig:
        merged = asdict(cls())
        merged.update(data)
        _validate_override_keys(cls, merged)
        return cls(**merged)


def default_segmentation_config() -> StageModelConfig:
    """Return the default Stage 1 reference segmentation model config."""
    return StageModelConfig(
        model_id=DEFAULT_SEGMENTATION_MODEL,
        stage="segmentation",
        max_model_len=16384,
        max_tokens=1024,
        first_pass_max_tokens=1024,
        retry_max_tokens=1536,
        temperature=0.0,
        precision="auto",
        quantization="auto",
        kv_cache_dtype="auto",
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        length_sort=True,
        prompt_variant="default",
        back_fraction=0.65,
    )


def default_citation_config() -> StageModelConfig:
    """Return the default Stage 2 multilingual citation parsing model config."""
    return StageModelConfig(
        model_id=DEFAULT_CITATION_MODEL,
        stage="citation",
        max_model_len=2048,
        max_tokens=512,
        first_pass_max_tokens=384,
        retry_max_tokens=512,
        temperature=0.0,
        precision="auto",
        quantization="auto",
        kv_cache_dtype="auto",
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        length_sort=True,
    )


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level configuration combining Stage 1, Stage 2, mitigations, and execution."""

    name: str = "default_pipeline"
    segmentation: StageModelConfig = field(default_factory=default_segmentation_config)
    citation: StageModelConfig = field(default_factory=default_citation_config)
    mitigations: MitigationConfig = field(default_factory=MitigationConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full pipeline config to plain dictionaries."""
        return asdict(self)

    def with_overrides(self, **kwargs: Any) -> PipelineConfig:
        """Return a new PipelineConfig applying nested or convenience flat overrides."""
        name = self.name
        seg = self.segmentation
        cit = self.citation
        mit = self.mitigations
        exe = self.execution

        mit_fields = {f.name for f in fields(MitigationConfig)}
        exe_fields = {f.name for f in fields(ExecutionConfig)}
        mit_updates: dict[str, Any] = {}
        exe_updates: dict[str, Any] = {}
        seg_updates: dict[str, Any] = {}
        cit_updates: dict[str, Any] = {}

        for key, value in kwargs.items():
            if value is None:
                continue
            if key == "name":
                name = str(value)
            elif key == "segmentation":
                if isinstance(value, StageModelConfig):
                    seg = value
                elif isinstance(value, Mapping):
                    seg_updates.update(value)
                else:
                    raise TypeError("segmentation override must be StageModelConfig or mapping")
            elif key == "citation":
                if isinstance(value, StageModelConfig):
                    cit = value
                elif isinstance(value, Mapping):
                    cit_updates.update(value)
                else:
                    raise TypeError("citation override must be StageModelConfig or mapping")
            elif key == "mitigations":
                if isinstance(value, MitigationConfig):
                    mit = value
                elif isinstance(value, Mapping):
                    mit_updates.update(value)
                else:
                    raise TypeError("mitigations override must be MitigationConfig or mapping")
            elif key == "execution":
                if isinstance(value, ExecutionConfig):
                    exe = value
                elif isinstance(value, Mapping):
                    exe_updates.update(value)
                else:
                    raise TypeError("execution override must be ExecutionConfig or mapping")
            elif key in (
                "precision",
                "quantization",
                "kv_cache_dtype",
                "tuning_profile",
                "block_size",
                "attention_backend",
                "async_scheduling",
                "speculative_method",
                "num_speculative_tokens",
                "length_sort",
                "enable_prefix_caching",
                "enable_chunked_prefill",
            ):
                seg_updates[key] = value
                cit_updates[key] = value
            elif key == "seg_model_id":
                seg_updates["model_id"] = value
            elif key == "citation_model_id":
                cit_updates["model_id"] = value
            elif key in mit_fields:
                mit_updates[key] = value
            elif key in exe_fields:
                exe_updates[key] = value
            else:
                raise ValueError(f"Unknown PipelineConfig override: {key!r}")

        if seg_updates:
            seg = seg.with_overrides(**seg_updates)
        if cit_updates:
            cit = cit.with_overrides(**cit_updates)
        if mit_updates:
            mit = mit.with_overrides(**mit_updates)
        if exe_updates:
            exe = exe.with_overrides(**exe_updates)

        return PipelineConfig(
            name=name,
            segmentation=seg,
            citation=cit,
            mitigations=mit,
            execution=exe,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PipelineConfig:
        """Construct a PipelineConfig from a full pipeline or single-stage YAML mapping."""
        if "stage" in data and "model_id" in data:
            stage_cfg = StageModelConfig.from_dict(data)
            if stage_cfg.stage == "segmentation":
                return cls(name=stage_cfg.model_id, segmentation=stage_cfg)
            return cls(name=stage_cfg.model_id, citation=stage_cfg)

        allowed_top = {"name", "segmentation", "citation", "mitigations", "execution"}
        unknown = sorted(set(data) - allowed_top)
        if unknown:
            raise ValueError(f"Unknown top-level PipelineConfig keys: {unknown}")

        seg = (
            StageModelConfig.from_dict(data["segmentation"], default_stage="segmentation")
            if "segmentation" in data and data["segmentation"] is not None
            else default_segmentation_config()
        )
        cit = (
            StageModelConfig.from_dict(data["citation"], default_stage="citation")
            if "citation" in data and data["citation"] is not None
            else default_citation_config()
        )
        mit = (
            MitigationConfig.from_dict(data["mitigations"])
            if "mitigations" in data and data["mitigations"] is not None
            else MitigationConfig()
        )
        exe = (
            ExecutionConfig.from_dict(data["execution"])
            if "execution" in data and data["execution"] is not None
            else ExecutionConfig()
        )
        return cls(
            name=str(data.get("name", "default_pipeline")),
            segmentation=seg,
            citation=cit,
            mitigations=mit,
            execution=exe,
        )


def _models_dir() -> Path:
    return Path(__file__).resolve().parent / "models"


def list_bundled_configs() -> list[str]:
    """Return sorted stems of bundled YAML config files in citation_reference_inference/models/."""
    models_dir = _models_dir()
    if not models_dir.is_dir():
        return []
    return sorted(p.stem for p in models_dir.glob("*.yaml"))


def _resolve_config_path(name_or_path: str | Path) -> Path:
    candidate = Path(name_or_path)
    if candidate.is_file():
        return candidate
    stem = str(name_or_path)
    if stem.endswith(".yaml") or stem.endswith(".yml"):
        bundled = _models_dir() / stem
    else:
        bundled = _models_dir() / f"{stem}.yaml"
    if bundled.is_file():
        return bundled
    available = ", ".join(list_bundled_configs())
    raise FileNotFoundError(
        f"Config {name_or_path!r} not found on disk or in bundled configs ({available})"
    )


def load_config(
    name_or_path: str | Path = "default_pipeline",
    *,
    force_fallback_yaml: bool = False,
) -> PipelineConfig:
    """Load a bundled or custom YAML config file into a validated PipelineConfig."""
    path = _resolve_config_path(name_or_path)
    data = parse_yaml_text(path.read_text(encoding="utf-8"), force_fallback=force_fallback_yaml)
    return PipelineConfig.from_dict(data)


def load_stage_config(
    name_or_path: str | Path,
    *,
    stage: str | None = None,
    force_fallback_yaml: bool = False,
) -> StageModelConfig:
    """Load a StageModelConfig from a single-stage or pipeline YAML config."""
    path = _resolve_config_path(name_or_path)
    data = parse_yaml_text(path.read_text(encoding="utf-8"), force_fallback=force_fallback_yaml)
    if "model_id" in data:
        return StageModelConfig.from_dict(data, default_stage=stage)
    cfg = PipelineConfig.from_dict(data)
    target = stage or "citation"
    if target == "segmentation":
        return cfg.segmentation
    if target == "citation":
        return cfg.citation
    raise ValueError(f"Unknown stage: {target!r}")
