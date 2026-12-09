"""GPU hardware detection, FP8 capability checks, and vLLM parameter auto-tuning."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import subprocess
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    from .config import StageModelConfig

logger = logging.getLogger(__name__)

_THROUGHPUT_CUDAGRAPH_LADDER: tuple[int, ...] = (
    1,
    2,
    4,
    8,
    16,
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    384,
    512,
    768,
    1024,
    1536,
    2048,
)


@dataclass(frozen=True)
class GPUInfo:
    """Hardware descriptor for a single visible CUDA GPU."""

    index: int
    name: str
    vram_mb: int
    compute_capability: tuple[int, int]

    @property
    def sm_arch(self) -> str:
        major, minor = self.compute_capability
        return f"sm_{major}{minor}"

    @property
    def vram_gb(self) -> float:
        return round(self.vram_mb / 1024.0, 2)

    @property
    def supports_fp8(self) -> bool:
        return supports_native_fp8(self.compute_capability)


def supports_native_fp8(cc: tuple[int, int]) -> bool:
    """Return True for Ada (sm_89), Hopper (sm_90), Blackwell (sm_100/sm_120), and newer."""
    major, minor = int(cc[0]), int(cc[1])
    return (major, minor) >= (8, 9)


def _detect_gpus_via_torch() -> list[GPUInfo] | None:
    try:
        import torch  # type: ignore

        if not torch.cuda.is_available():
            return []
        gpus: list[GPUInfo] = []
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            cc = tuple(int(x) for x in torch.cuda.get_device_capability(idx))
            gpus.append(
                GPUInfo(
                    index=idx,
                    name=str(props.name),
                    vram_mb=int(props.total_memory // (1024 * 1024)),
                    compute_capability=(cc[0], cc[1]),
                )
            )
        return gpus
    except Exception:
        return None


def _filter_gpus_by_visible_devices(
    gpus: Sequence[GPUInfo],
    env: Mapping[str, str] | None = None,
    *,
    uuid_by_index: Mapping[int, str] | None = None,
) -> list[GPUInfo]:
    """Filter and reorder detected physical GPUs against CUDA_VISIBLE_DEVICES when set."""
    source_env = os.environ if env is None else env
    raw = source_env.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return list(gpus)

    stripped = raw.strip()
    if not stripped or stripped.lower() in ("-1", "none", "void"):
        return []

    by_index = {g.index: g for g in gpus}
    by_uuid: dict[str, GPUInfo] = {}
    if uuid_by_index:
        for gpu in gpus:
            uid = uuid_by_index.get(gpu.index)
            if uid:
                by_uuid[uid] = gpu

    selected: list[GPUInfo] = []
    seen_indices: set[int] = set()
    for token in stripped.split(","):
        tok = token.strip()
        if not tok:
            continue
        matched: GPUInfo | None = None
        if tok.isdigit():
            matched = by_index.get(int(tok))
        else:
            matched = by_uuid.get(tok)
            if matched is None and by_uuid:
                for uid, gpu in by_uuid.items():
                    if uid.startswith(tok):
                        matched = gpu
                        break
        if matched is not None and matched.index not in seen_indices:
            selected.append(matched)
            seen_indices.add(matched.index)
    return selected


def _detect_gpus_via_nvidia_smi(env: Mapping[str, str] | None = None) -> list[GPUInfo]:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,compute_cap,uuid",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
    except Exception:
        return []

    gpus: list[GPUInfo] = []
    uuid_by_index: dict[int, str] = {}
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            idx = int(parts[0])
            name = parts[1]
            vram_mb = int(float(parts[2]))
            cc_parts = parts[3].split(".")
            cc = (int(cc_parts[0]), int(cc_parts[1]) if len(cc_parts) > 1 else 0)
            gpus.append(GPUInfo(index=idx, name=name, vram_mb=vram_mb, compute_capability=cc))
            if len(parts) >= 5 and parts[4]:
                uuid_by_index[idx] = parts[4]
        except ValueError:
            continue
    return _filter_gpus_by_visible_devices(gpus, env=env, uuid_by_index=uuid_by_index)


def detect_gpus(
    *,
    allow_nvidia_smi: bool = True,
    env: Mapping[str, str] | None = None,
) -> list[GPUInfo]:
    """Detect visible CUDA GPUs via PyTorch with optional nvidia-smi fallback."""
    torch_gpus = _detect_gpus_via_torch()
    if torch_gpus is not None:
        return torch_gpus
    if allow_nvidia_smi:
        return _detect_gpus_via_nvidia_smi(env=env)
    return []


def get_physical_gpu_ids(
    env: Mapping[str, str] | None = None,
    *,
    gpus: Sequence[GPUInfo] | None = None,
) -> list[int | str]:
    """Return physical GPU identifiers honoring CUDA_VISIBLE_DEVICES."""
    source_env = os.environ if env is None else env
    raw = source_env.get("CUDA_VISIBLE_DEVICES")
    if raw is not None:
        stripped = raw.strip()
        if not stripped or stripped.lower() in ("-1", "none", "void"):
            return []
        out: list[int | str] = []
        for token in stripped.split(","):
            tok = token.strip()
            if not tok:
                continue
            out.append(int(tok) if tok.isdigit() else tok)
        return out

    detected = list(gpus) if gpus is not None else detect_gpus()
    return [g.index for g in detected]


def _build_throughput_compilation_config(max_num_seqs: int) -> dict[str, Any]:
    cg_max = min(int(max_num_seqs), 2048)
    return {
        "max_cudagraph_capture_size": cg_max,
        "cudagraph_capture_sizes": [s for s in _THROUGHPUT_CUDAGRAPH_LADDER if s <= cg_max],
    }


def recommend_vllm_kwargs(
    gpus: Sequence[GPUInfo],
    stage: str,
    precision: str = "auto",
    *,
    max_model_len: int | None = None,
    tuning_profile: str = "standard",
) -> dict[str, Any]:
    """Select empirically tuned vLLM engine kwargs for the target GPU tier and stage."""
    if stage not in ("segmentation", "citation"):
        raise ValueError(f"stage must be 'segmentation' or 'citation', got {stage!r}")

    norm_prec = precision.strip().lower()
    if norm_prec == "bfloat16":
        norm_prec = "bf16"
    if norm_prec not in ("auto", "fp8", "bf16"):
        raise ValueError(f"precision must be 'auto', 'fp8', or 'bf16', got {precision!r}")

    if not isinstance(tuning_profile, str):
        raise ValueError(
            f"tuning_profile must be 'standard' or 'throughput', got {tuning_profile!r}"
        )
    norm_profile = tuning_profile.strip().lower()
    if norm_profile not in ("standard", "throughput"):
        raise ValueError(
            f"tuning_profile must be 'standard' or 'throughput', got {tuning_profile!r}"
        )

    resolved_max_len = (
        max_model_len if max_model_len is not None else (16384 if stage == "segmentation" else 2048)
    )

    min_cc: tuple[int, int] | None = None
    if gpus:
        min_cc = min(g.compute_capability for g in gpus)
        min_vram_mb = min(g.vram_mb for g in gpus)
        can_fp8 = supports_native_fp8(min_cc)
        if norm_prec == "fp8" and not can_fp8:
            logger.warning(
                "Requested fp8 precision on %s (< sm_89); falling back to bfloat16.",
                f"sm_{min_cc[0]}{min_cc[1]}",
            )
        use_fp8 = norm_prec in ("auto", "fp8") and can_fp8
    else:
        min_vram_mb = 24_000
        use_fp8 = norm_prec == "fp8"

    if norm_profile == "standard":
        if min_vram_mb >= 75_000:
            gpu_memory_utilization = 0.92
            max_num_seqs = (1024 if use_fp8 else 512) if stage == "citation" else 256
            max_num_batched_tokens = 32768 if use_fp8 else 16384
        elif min_vram_mb >= 38_000:
            gpu_memory_utilization = 0.92
            max_num_seqs = 512 if stage == "citation" else 128
            max_num_batched_tokens = 16384
        else:
            gpu_memory_utilization = 0.88
            max_num_seqs = 256 if stage == "citation" else 64
            max_num_batched_tokens = 8192
    else:
        if min_vram_mb >= 75_000:
            gpu_memory_utilization = 0.92
            if stage == "citation":
                max_num_seqs = (
                    2048 if (use_fp8 and min_vram_mb >= 90_000) else (1536 if use_fp8 else 1024)
                )
            else:
                max_num_seqs = 256
            max_num_batched_tokens = 65536 if use_fp8 else 32768
        elif min_vram_mb >= 38_000:
            gpu_memory_utilization = 0.92
            max_num_seqs = (1024 if use_fp8 else 512) if stage == "citation" else 128
            max_num_batched_tokens = 32768 if use_fp8 else 16384
        else:
            gpu_memory_utilization = 0.88
            max_num_seqs = (512 if use_fp8 else 256) if stage == "citation" else 64
            max_num_batched_tokens = 16384 if use_fp8 else 8192

    kwargs: dict[str, Any] = {
        "dtype": "bfloat16",
        "max_model_len": resolved_max_len,
        "enable_prefix_caching": True,
        "enable_chunked_prefill": True,
        "gpu_memory_utilization": gpu_memory_utilization,
        "max_num_seqs": max_num_seqs,
        "max_num_batched_tokens": max_num_batched_tokens,
    }
    if use_fp8:
        kwargs["quantization"] = "fp8"
        kwargs["kv_cache_dtype"] = "fp8"
    else:
        kwargs["kv_cache_dtype"] = "auto"

    if norm_profile == "throughput":
        kwargs["block_size"] = 16
        kwargs["async_scheduling"] = True
        kwargs["disable_log_stats"] = True
        kwargs["compilation_config"] = _build_throughput_compilation_config(max_num_seqs)
        # Keep segmentation on default FlashAttention for higher JSON/ref_starts fidelity and faster boot.
        if stage == "citation" and min_cc is not None and min_cc >= (8, 9):
            kwargs["attention_backend"] = "FLASHINFER"

    return kwargs


def resolve_stage_vllm_kwargs(
    stage_cfg: StageModelConfig,
    gpus: Sequence[GPUInfo],
    *,
    precision_override: str | None = None,
) -> dict[str, Any]:
    """Resolve effective vLLM engine kwargs for a stage config and target GPUs."""
    kwargs = recommend_vllm_kwargs(
        gpus,
        stage_cfg.stage,
        precision=precision_override or stage_cfg.resolve_precision(),
        max_model_len=stage_cfg.max_model_len,
        tuning_profile=stage_cfg.tuning_profile,
    )
    kwargs["enable_prefix_caching"] = stage_cfg.enable_prefix_caching
    kwargs["enable_chunked_prefill"] = stage_cfg.enable_chunked_prefill

    if stage_cfg.gpu_memory_utilization is not None:
        kwargs["gpu_memory_utilization"] = stage_cfg.gpu_memory_utilization
    if stage_cfg.max_num_seqs is not None:
        kwargs["max_num_seqs"] = stage_cfg.max_num_seqs
    if stage_cfg.max_num_batched_tokens is not None:
        kwargs["max_num_batched_tokens"] = stage_cfg.max_num_batched_tokens
    if stage_cfg.block_size is not None:
        kwargs["block_size"] = stage_cfg.block_size
    if stage_cfg.attention_backend is not None:
        kwargs["attention_backend"] = stage_cfg.attention_backend
    if stage_cfg.async_scheduling is not None:
        kwargs["async_scheduling"] = stage_cfg.async_scheduling

    if (
        stage_cfg.gpu_memory_utilization is not None
        and stage_cfg.gpu_memory_utilization <= 0.50
        and stage_cfg.max_num_seqs is None
        and gpus
        and min(g.vram_mb for g in gpus) < 75_000
    ):
        kwargs["max_num_seqs"] = max(64, int(kwargs["max_num_seqs"]) // 2)
        if stage_cfg.max_num_batched_tokens is None:
            kwargs["max_num_batched_tokens"] = max(
                8192, int(kwargs["max_num_batched_tokens"]) // 2
            )

    if stage_cfg.kv_cache_dtype == "bf16":
        kwargs["kv_cache_dtype"] = "auto"
    elif stage_cfg.kv_cache_dtype == "fp8":
        if not gpus or all(g.supports_fp8 for g in gpus):
            kwargs["kv_cache_dtype"] = "fp8"
        else:
            logger.warning(
                "Requested kv_cache_dtype=fp8 on GPUs without native FP8 support; using auto."
            )
            kwargs["kv_cache_dtype"] = "auto"

    if stage_cfg.speculative_method is not None:
        kwargs["speculative_config"] = {
            "method": stage_cfg.speculative_method,
            "num_speculative_tokens": stage_cfg.num_speculative_tokens or 5,
        }

    if "compilation_config" in kwargs:
        comp_cfg = dict(kwargs["compilation_config"])
        comp_cfg.update(_build_throughput_compilation_config(int(kwargs["max_num_seqs"])))
        kwargs["compilation_config"] = comp_cfg

    return kwargs


def recommend_pipeline_gpu_split(
    num_gpus: int,
    gpus: Sequence[GPUInfo] | None = None,
) -> tuple[list[int], list[int]]:
    """Assign GPU indices to Stage 1 segmentation and Stage 2 citation parsing pools.

    Calibrated to measured Stage 1 : Stage 2 throughput ratios:
    - 1 GPU: time-sliced on [0]
    - 2 GPUs: 1:1
    - 4 GPUs: 1:3
    - 8 GPUs on H100/H200 (>= 75 GB or sm_90+): 2:6 (~1:3 ratio)
    - 8 GPUs on L40S/mid-tier (< 75 GB and < sm_90): 3:5 (~3:5 ratio)
    """
    if num_gpus <= 0:
        raise ValueError(f"num_gpus must be >= 1, got {num_gpus!r}")

    if gpus and len(gpus) >= num_gpus:
        indices = [int(g.index) for g in gpus[:num_gpus]]
    else:
        indices = list(range(num_gpus))

    if num_gpus == 1:
        return ([indices[0]], [indices[0]])

    is_mid_tier = bool(
        gpus
        and min(g.vram_mb for g in gpus[:num_gpus]) < 75_000
        and min(g.compute_capability for g in gpus[:num_gpus]) < (9, 0)
    )

    if is_mid_tier:
        seg_count = max(1, min(num_gpus - 1, (num_gpus * 3) // 8))
    else:
        seg_count = max(1, min(num_gpus - 1, num_gpus // 4))

    return (indices[:seg_count], indices[seg_count:])
