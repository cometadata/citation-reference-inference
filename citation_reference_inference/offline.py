"""In-process vLLM engine runner with defensive kwargs, FP8 fallbacks, guided retry, and DP."""

from __future__ import annotations

from dataclasses import dataclass, fields as dc_fields, is_dataclass
import gc
import inspect
import json
import logging
import multiprocessing as mp
import os
import queue
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from .config import StageModelConfig
from .gpu import GPUInfo, detect_gpus, get_physical_gpu_ids, resolve_stage_vllm_kwargs
from .prompts import (
    CITATION_JSON_SCHEMA,
    CompiledChatTemplate,
    SEGMENTATION_JSON_SCHEMA,
    format_qwen3_chat_prompts_batch,
    length_sort_items,
    parse_citation_json,
    parse_segmentation_json,
    unsort_items,
)

logger = logging.getLogger(__name__)

_PERF_COMPAT_TRIGGER_KEYS: tuple[str, ...] = (
    "attention_backend",
    "compilation_config",
    "async_scheduling",
    "block_size",
    "speculative_config",
)
_PERF_COMPAT_DROP_KEYS: tuple[str, ...] = (
    "attention_backend",
    "compilation_config",
    "async_scheduling",
    "disable_log_stats",
    "block_size",
    "speculative_config",
)


@dataclass
class GenerationOutput:
    """Normalized model generation output for one prompt."""

    text: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str = "stop"
    retried_guided: bool = False

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state.pop("_parsed_cache", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)


def get_cached_parse(
    output: GenerationOutput,
    *,
    task: str,
    num_blocks: int | None = None,
) -> tuple[dict[str, Any] | None, bool, list[str]]:
    """Parse and validate output.text at most once per (text, task, num_blocks)."""
    cached = getattr(output, "_parsed_cache", None)
    if (
        cached is not None
        and cached[0] is output.text
        and cached[1] == task
        and cached[2] == num_blocks
    ):
        return cached[3]

    if task == "citation":
        result = parse_citation_json(output.text)
    elif task == "segmentation":
        result = parse_segmentation_json(output.text, num_blocks=num_blocks)
    else:
        raise ValueError(f"Unsupported task for parse check: {task!r}")

    object.__setattr__(output, "_parsed_cache", (output.text, task, num_blocks, result))
    return result


def _accepted_config_fields(config_cls: Any) -> set[str] | None:
    if is_dataclass(config_cls):
        return {f.name for f in dc_fields(config_cls)}
    model_fields = getattr(config_cls, "model_fields", None)
    if isinstance(model_fields, Mapping):
        return set(model_fields.keys())
    try:
        target = config_cls.__init__ if inspect.isclass(config_cls) else config_cls
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return None
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return None
    return {
        name
        for name, param in sig.parameters.items()
        if name != "self"
        and param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    }


def filter_vllm_engine_kwargs(
    llm_cls: Any,
    kwargs: Mapping[str, Any],
    *,
    engine_args_cls: Any | None = None,
    compilation_config_cls: Any | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Filter engine kwargs against LLM.__init__, EngineArgs, and nested CompilationConfig."""
    target = llm_cls.__init__ if inspect.isclass(llm_cls) else llm_cls
    sig = inspect.signature(target)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    accepted: set[str] = {
        name
        for name, param in sig.parameters.items()
        if name != "self"
        and param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    }

    engine_args_inspected = False
    ea_has_var_kw = False
    if has_var_kw:
        ea_cls = engine_args_cls
        if ea_cls is None and getattr(llm_cls, "__module__", "").startswith("vllm"):
            try:
                from vllm.engine.arg_utils import EngineArgs  # type: ignore

                ea_cls = EngineArgs
            except Exception:
                ea_cls = None

        if ea_cls is not None:
            if is_dataclass(ea_cls):
                accepted.update(f.name for f in dc_fields(ea_cls))
                engine_args_inspected = True
            else:
                ea_sig = inspect.signature(ea_cls.__init__ if inspect.isclass(ea_cls) else ea_cls)
                ea_has_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in ea_sig.parameters.values()
                )
                if not ea_has_var_kw:
                    accepted.update(
                        name
                        for name, param in ea_sig.parameters.items()
                        if name != "self"
                        and param.kind
                        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                    )
                    engine_args_inspected = True

    if has_var_kw and (ea_has_var_kw or not engine_args_inspected):
        filtered = dict(kwargs)
        dropped: list[str] = []
    else:
        filtered = {}
        dropped = []
        for key, val in kwargs.items():
            if key in accepted:
                filtered[key] = val
            else:
                dropped.append(key)

    raw_comp = filtered.get("compilation_config")
    if isinstance(raw_comp, Mapping):
        cc_cls = compilation_config_cls
        if cc_cls is None and getattr(llm_cls, "__module__", "").startswith("vllm"):
            try:
                from vllm.config import CompilationConfig  # type: ignore

                cc_cls = CompilationConfig
            except Exception:
                cc_cls = None
        if cc_cls is not None:
            accepted_cc = _accepted_config_fields(cc_cls)
            if accepted_cc is not None:
                kept_cc: dict[str, Any] = {}
                for sub_key, sub_val in raw_comp.items():
                    if sub_key in accepted_cc:
                        kept_cc[sub_key] = sub_val
                    else:
                        dropped.append(f"compilation_config.{sub_key}")
                filtered["compilation_config"] = kept_cc

    return filtered, dropped


def _collect_sampling_param_names(sampling_params_cls: Any) -> set[str]:
    names: set[str] = set()
    struct_fields = getattr(sampling_params_cls, "__struct_fields__", None)
    if struct_fields:
        names.update(struct_fields)
    if hasattr(sampling_params_cls, "__annotations__"):
        names.update(sampling_params_cls.__annotations__.keys())
    try:
        target = (
            sampling_params_cls.__init__
            if inspect.isclass(sampling_params_cls)
            else sampling_params_cls
        )
        sig = inspect.signature(target)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if has_var_kw:
            return set()
        for pname, param in sig.parameters.items():
            if pname != "self" and param.kind not in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                names.add(pname)
    except Exception:
        pass
    return names


def _resolve_vllm_guided_cls(cls_name: str) -> Any | None:
    for mod_name in ("vllm.sampling_params", "vllm"):
        try:
            mod = __import__(mod_name, fromlist=[cls_name])
            cls = getattr(mod, cls_name, None)
            if cls is not None:
                return cls
        except Exception:
            continue
    return None


def build_sampling_params(
    max_tokens: int,
    temperature: float = 0.0,
    json_schema: dict[str, Any] | None = None,
    *,
    sampling_params_cls: Any | None = None,
    structured_outputs_cls: Any | None = None,
    guided_decoding_cls: Any | None = None,
) -> tuple[Any, str | None]:
    """Build greedy SamplingParams with version-agnostic guided-JSON schema support."""
    sp_cls = sampling_params_cls
    using_real_vllm = False
    if sp_cls is None:
        from vllm import SamplingParams  # type: ignore

        sp_cls = SamplingParams
        using_real_vllm = True

    base_kwargs: dict[str, Any] = {"temperature": temperature, "max_tokens": max_tokens}
    if json_schema is None:
        return sp_cls(**base_kwargs), None

    accepted_names = _collect_sampling_param_names(sp_cls)
    candidates: list[tuple[str, str, Any | None]] = [
        (
            "StructuredOutputsParams",
            "structured_outputs",
            structured_outputs_cls
            if structured_outputs_cls is not None
            else (_resolve_vllm_guided_cls("StructuredOutputsParams") if using_real_vllm else None),
        ),
        (
            "GuidedDecodingParams",
            "guided_decoding",
            guided_decoding_cls
            if guided_decoding_cls is not None
            else (_resolve_vllm_guided_cls("GuidedDecodingParams") if using_real_vllm else None),
        ),
    ]

    last_error: Exception | None = None
    for cls_name, param_name, constraint_cls in candidates:
        if constraint_cls is None:
            continue
        if accepted_names and param_name not in accepted_names:
            continue
        for schema_arg in (json_schema, json.dumps(json_schema)):
            try:
                constraint = constraint_cls(json=schema_arg)
                return sp_cls(**base_kwargs, **{param_name: constraint}), cls_name
            except Exception as exc:
                last_error = exc

    logger.warning(
        "Guided JSON decoding unavailable (neither StructuredOutputsParams nor GuidedDecodingParams "
        "succeeded%s); continuing with unconstrained SamplingParams.",
        f": {last_error}" if last_error is not None else "",
    )
    return sp_cls(**base_kwargs), None


def destroy_vllm_engine(llm: Any) -> None:
    """Release vLLM engine workers and CUDA memory cleanly."""
    if llm is None:
        return
    is_real_vllm = getattr(type(llm), "__module__", "").startswith("vllm")
    try:
        engine = getattr(llm, "llm_engine", None)
        core = getattr(engine, "engine_core", None)
        if core is not None and hasattr(core, "shutdown"):
            core.shutdown()
    except Exception:
        pass
    try:
        if hasattr(llm, "close") and callable(llm.close):
            llm.close()
    except Exception:
        pass

    if is_real_vllm:
        try:
            from vllm.distributed.parallel_state import (  # type: ignore
                destroy_distributed_environment,
                destroy_model_parallel,
            )

            destroy_model_parallel()
            destroy_distributed_environment()
        except Exception:
            pass

    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if is_real_vllm:
                time.sleep(0.25)
    except Exception:
        pass


def needs_guided_retry(
    output: GenerationOutput,
    *,
    task: str,
    first_pass_max_tokens: int,
    num_blocks: int | None = None,
) -> bool:
    """Return True when Pass 1 output failed schema validation or hit the token ceiling."""
    if output.finish_reason == "length":
        return True
    if task not in ("citation", "segmentation"):
        raise ValueError(f"Unsupported task for retry check: {task!r}")
    parsed, is_valid, _ = get_cached_parse(output, task=task, num_blocks=num_blocks)
    if parsed is None or not is_valid:
        return True

    if (
        output.finish_reason not in ("stop", "end_turn")
        and output.output_tokens > 0
        and output.output_tokens >= first_pass_max_tokens
    ):
        return True
    return False


def _select_retry_output(
    pass1: GenerationOutput,
    pass2: GenerationOutput,
    *,
    task: str,
    num_blocks: int | None = None,
) -> GenerationOutput:
    """Keep Pass-1 parseable dict output when Pass-2 guided retry fails JSON decoding."""
    effective_task = "citation" if task == "citation" else "segmentation"
    p1_obj, _p1_ok, _ = get_cached_parse(pass1, task=effective_task, num_blocks=num_blocks)
    p2_obj, _p2_ok, _ = get_cached_parse(pass2, task=effective_task, num_blocks=num_blocks)

    if p2_obj is None and p1_obj is not None:
        pass1.retried_guided = True
        return pass1
    pass2.retried_guided = True
    return pass2


def _extract_generation_output(raw_item: Any) -> GenerationOutput:
    if isinstance(raw_item, GenerationOutput):
        return raw_item
    if isinstance(raw_item, str):
        return GenerationOutput(text=raw_item)
    if isinstance(raw_item, dict):
        return GenerationOutput(
            text=str(raw_item.get("text", "")),
            prompt_tokens=int(raw_item.get("prompt_tokens", 0)),
            output_tokens=int(raw_item.get("output_tokens", 0)),
            finish_reason=str(raw_item.get("finish_reason", "stop")),
        )

    outputs = getattr(raw_item, "outputs", None)
    if outputs:
        comp = outputs[0]
        p_ids = getattr(raw_item, "prompt_token_ids", None)
        o_ids = getattr(comp, "token_ids", None)
        return GenerationOutput(
            text=str(getattr(comp, "text", "")),
            prompt_tokens=len(p_ids) if p_ids is not None else 0,
            output_tokens=len(o_ids) if o_ids is not None else 0,
            finish_reason=str(getattr(comp, "finish_reason", "stop") or "stop"),
        )
    return GenerationOutput(text=str(raw_item))


def _resolve_tokens_prompt_cls() -> Any | None:
    for mod_name in ("vllm.inputs", "vllm"):
        try:
            mod = __import__(mod_name, fromlist=["TokensPrompt"])
            cls = getattr(mod, "TokensPrompt", None)
            if cls is not None:
                return cls
        except Exception:
            continue
    return None


def _build_engine_kwargs(stage_cfg: StageModelConfig, gpus: Sequence[GPUInfo]) -> dict[str, Any]:
    return resolve_stage_vllm_kwargs(stage_cfg, gpus)


class OfflineVLLMEngine:
    """Single-replica in-process vLLM engine with automatic FP8 fallback and Pass-2 guided retry."""

    def __init__(
        self,
        stage_cfg: StageModelConfig,
        *,
        gpus: Sequence[GPUInfo] | None = None,
        llm_cls: Any | None = None,
        llm_factory: Callable[..., Any] | None = None,
        sampling_params_cls: Any | None = None,
        structured_outputs_cls: Any | None = None,
        guided_decoding_cls: Any | None = None,
        tokenizer: Any | None = None,
        probe_on_init: bool | None = None,
    ) -> None:
        self.stage_cfg = stage_cfg
        self.gpus = list(gpus) if gpus is not None else detect_gpus()
        self._llm_cls = llm_cls
        self._llm_factory = llm_factory
        self._sampling_params_cls = sampling_params_cls
        self._structured_outputs_cls = structured_outputs_cls
        self._guided_decoding_cls = guided_decoding_cls
        self.tokenizer = tokenizer
        self._using_custom_backend = llm_cls is not None or llm_factory is not None
        self._probe_on_init = False if probe_on_init is None else bool(probe_on_init)
        self._compiled_templates: dict[str, CompiledChatTemplate] = {}

        self.init_metadata: dict[str, Any] = {
            "model_id": stage_cfg.model_id,
            "stage": stage_cfg.stage,
            "fallbacks": [],
        }
        self.llm: Any = self._initialize_engine()

    def _resolve_llm_constructor(self) -> Any:
        if self._llm_factory is not None:
            return self._llm_factory
        if self._llm_cls is not None:
            return self._llm_cls
        from vllm import LLM  # type: ignore

        return LLM

    def _get_tokenizer(self) -> Any | None:
        if self.tokenizer is not None:
            return self.tokenizer
        if not self._using_custom_backend and self.llm is not None:
            getter = getattr(self.llm, "get_tokenizer", None)
            if callable(getter):
                try:
                    tok = getter()
                    if tok is not None:
                        self.tokenizer = tok
                        return tok
                except Exception:
                    return None
        return None

    def _initialize_engine(self) -> Any:
        ctor = self._resolve_llm_constructor()
        primary = _build_engine_kwargs(self.stage_cfg, self.gpus)
        attempts: list[tuple[str, dict[str, Any]]] = [("primary", dict(primary))]

        if primary.get("kv_cache_dtype") == "fp8":
            kv_alt = dict(primary)
            kv_alt["kv_cache_dtype"] = "auto"
            attempts.append(("kv_cache_auto_fallback", kv_alt))

        if any(key in primary for key in _PERF_COMPAT_TRIGGER_KEYS):
            perf_alt = dict(primary)
            for key in _PERF_COMPAT_DROP_KEYS:
                perf_alt.pop(key, None)
            perf_alt["kv_cache_dtype"] = (
                "fp8" if primary.get("kv_cache_dtype") == "fp8" else "auto"
            )
            attempts.append(("perf_compat_fallback", perf_alt))
            if primary.get("kv_cache_dtype") == "fp8":
                attempts.append(
                    ("perf_compat_kv_auto_fallback", {**perf_alt, "kv_cache_dtype": "auto"})
                )

        if primary.get("quantization") == "fp8" and self.stage_cfg.resolve_precision() == "auto":
            bf16_cfg = self.stage_cfg.with_overrides(
                precision="bf16",
                quantization="bf16",
                kv_cache_dtype="auto",
                tuning_profile="standard",
            )
            bf16_alt = _build_engine_kwargs(bf16_cfg, self.gpus)
            attempts.append(("bf16_precision_fallback", bf16_alt))

        last_exc: Exception | None = None
        for label, cand_kwargs in attempts:
            filtered, dropped = filter_vllm_engine_kwargs(ctor, cand_kwargs)
            llm: Any = None
            try:
                t0 = time.perf_counter()
                llm = ctor(model=self.stage_cfg.model_id, **filtered)
                if self._probe_on_init:
                    probe_sp, _ = build_sampling_params(
                        max_tokens=4,
                        temperature=0.0,
                        sampling_params_cls=self._sampling_params_cls,
                    )
                    self._invoke_generate(llm, ["{}"], probe_sp)
                self.init_metadata["init_elapsed_s"] = round(time.perf_counter() - t0, 3)
                self.init_metadata["used_engine_kwargs"] = filtered
                self.init_metadata["dropped_engine_kwargs"] = dropped
                self.init_metadata["selected_attempt"] = label
                self.init_metadata["kv_cache_dtype_actual"] = filtered.get("kv_cache_dtype", "auto")
                self.init_metadata["precision_actual"] = (
                    "fp8" if filtered.get("quantization") == "fp8" else "bf16"
                )
                return llm
            except Exception as exc:
                last_exc = exc
                if llm is not None:
                    destroy_vllm_engine(llm)
                logger.warning(
                    "vLLM init attempt %s failed for %s: %s: %s",
                    label,
                    self.stage_cfg.model_id,
                    type(exc).__name__,
                    exc,
                )
                self.init_metadata["fallbacks"].append(
                    {"attempt": label, "error": f"{type(exc).__name__}: {exc}"}
                )

        raise RuntimeError(
            f"All vLLM engine initialization attempts failed for {self.stage_cfg.model_id}: {last_exc}"
        ) from last_exc

    @staticmethod
    def _invoke_generate(llm: Any, prompts: list[Any], sampling_params: Any) -> list[Any]:
        gen_kwargs: dict[str, Any] = {}
        try:
            if "use_tqdm" in inspect.signature(llm.generate).parameters:
                gen_kwargs["use_tqdm"] = False
        except Exception:
            pass
        return list(llm.generate(prompts, sampling_params, **gen_kwargs))

    def _generate_raw_items(
        self,
        items: Sequence[Any],
        sampling_params: Any,
        *,
        length_sort: bool = True,
        lengths: Sequence[int] | None = None,
    ) -> list[GenerationOutput]:
        if not items:
            return []
        item_list = list(items)
        if length_sort and len(item_list) > 1:
            if lengths is not None:
                sorted_indices, inv_perm = length_sort_items(
                    list(range(len(item_list))),
                    key_fn=lambda idx: lengths[idx],
                    descending=True,
                )
                sorted_items = [item_list[idx] for idx in sorted_indices]
            else:
                sorted_items, inv_perm = length_sort_items(item_list, len, descending=True)
            raw_outputs = self._invoke_generate(self.llm, sorted_items, sampling_params)
            restored = unsort_items(raw_outputs, inv_perm)
        else:
            restored = self._invoke_generate(self.llm, item_list, sampling_params)
        return [_extract_generation_output(item) for item in restored]

    def generate_raw(
        self,
        prompts: Sequence[str],
        sampling_params: Any,
        *,
        length_sort: bool = True,
    ) -> list[GenerationOutput]:
        """Run a single generation pass with optional longest-first length sorting."""
        return self._generate_raw_items(prompts, sampling_params, length_sort=length_sort)

    def _generate_two_pass(
        self,
        items: Sequence[Any],
        *,
        lengths: Sequence[int] | None = None,
        task: str | None = None,
        first_pass_max_tokens: int | None = None,
        retry_max_tokens: int | None = None,
        selective_guided_retry: bool = True,
        length_sort: bool | None = None,
        block_counts: Sequence[int | None] | None = None,
    ) -> list[GenerationOutput]:
        if not items:
            return []

        active_task = task or self.stage_cfg.stage
        pass1_tokens = (
            first_pass_max_tokens
            if first_pass_max_tokens is not None
            else self.stage_cfg.first_pass_max_tokens
        )
        pass2_tokens = (
            retry_max_tokens
            if retry_max_tokens is not None
            else self.stage_cfg.retry_max_tokens
        )
        do_sort = self.stage_cfg.length_sort if length_sort is None else length_sort

        sp_pass1, _ = build_sampling_params(
            max_tokens=pass1_tokens,
            temperature=self.stage_cfg.temperature,
            json_schema=None,
            sampling_params_cls=self._sampling_params_cls,
        )
        outputs = self._generate_raw_items(
            items,
            sp_pass1,
            length_sort=do_sort,
            lengths=lengths,
        )

        if not selective_guided_retry:
            return outputs

        retry_indices: list[int] = []
        for idx, out in enumerate(outputs):
            num_blocks = block_counts[idx] if block_counts is not None else None
            if needs_guided_retry(
                out,
                task=active_task,
                first_pass_max_tokens=pass1_tokens,
                num_blocks=num_blocks,
            ):
                retry_indices.append(idx)

        if not retry_indices:
            return outputs

        schema = CITATION_JSON_SCHEMA if active_task == "citation" else SEGMENTATION_JSON_SCHEMA
        sp_pass2, _ = build_sampling_params(
            max_tokens=pass2_tokens,
            temperature=self.stage_cfg.temperature,
            json_schema=schema,
            sampling_params_cls=self._sampling_params_cls,
            structured_outputs_cls=self._structured_outputs_cls,
            guided_decoding_cls=self._guided_decoding_cls,
        )
        retry_items = [items[i] for i in retry_indices]
        retry_lengths = [lengths[i] for i in retry_indices] if lengths is not None else None
        retried_outputs = self._generate_raw_items(
            retry_items,
            sp_pass2,
            length_sort=do_sort,
            lengths=retry_lengths,
        )
        for orig_idx, retried in zip(retry_indices, retried_outputs):
            num_blocks = block_counts[orig_idx] if block_counts is not None else None
            outputs[orig_idx] = _select_retry_output(
                outputs[orig_idx],
                retried,
                task=active_task,
                num_blocks=num_blocks,
            )

        return outputs

    def generate_with_retry(
        self,
        prompts: Sequence[str],
        *,
        task: str | None = None,
        first_pass_max_tokens: int | None = None,
        retry_max_tokens: int | None = None,
        selective_guided_retry: bool = True,
        length_sort: bool | None = None,
        block_counts: Sequence[int | None] | None = None,
    ) -> list[GenerationOutput]:
        """Run Pass 1 unconstrained greedy decoding and selectively retry invalid rows with guided JSON."""
        return self._generate_two_pass(
            prompts,
            lengths=None,
            task=task,
            first_pass_max_tokens=first_pass_max_tokens,
            retry_max_tokens=retry_max_tokens,
            selective_guided_retry=selective_guided_retry,
            length_sort=length_sort,
            block_counts=block_counts,
        )

    def generate_chat_with_retry(
        self,
        system_prompt: str,
        user_contents: Sequence[str],
        *,
        task: str | None = None,
        first_pass_max_tokens: int | None = None,
        retry_max_tokens: int | None = None,
        selective_guided_retry: bool = True,
        length_sort: bool | None = None,
        block_counts: Sequence[int | None] | None = None,
    ) -> list[GenerationOutput]:
        """Run two-pass generation from chat turns using pre-tokenized TokensPrompt on vLLM."""
        if not user_contents:
            return []

        if not self._using_custom_backend:
            tok = self._get_tokenizer()
            if tok is not None:
                token_id_lists: list[list[int]] | None = None
                try:
                    tmpl = self._compiled_templates.get(system_prompt)
                    if tmpl is None:
                        tmpl = CompiledChatTemplate(tok, system_prompt)
                        self._compiled_templates[system_prompt] = tmpl
                    token_id_lists = tmpl.encode_batch(user_contents)
                except Exception as exc:
                    logger.warning(
                        "Pre-tokenization fallback to string prompts for %s: %s: %s",
                        self.stage_cfg.model_id,
                        type(exc).__name__,
                        exc,
                    )
                    token_id_lists = None

                if token_id_lists is not None:
                    tp_cls = _resolve_tokens_prompt_cls()
                    if tp_cls is not None:
                        token_prompts: list[Any] = [
                            tp_cls(prompt_token_ids=ids) for ids in token_id_lists
                        ]
                    else:
                        token_prompts = [{"prompt_token_ids": ids} for ids in token_id_lists]
                    token_lengths = [len(ids) for ids in token_id_lists]
                    return self._generate_two_pass(
                        token_prompts,
                        lengths=token_lengths,
                        task=task,
                        first_pass_max_tokens=first_pass_max_tokens,
                        retry_max_tokens=retry_max_tokens,
                        selective_guided_retry=selective_guided_retry,
                        length_sort=length_sort,
                        block_counts=block_counts,
                    )

        prompts = format_qwen3_chat_prompts_batch(
            system_prompt,
            user_contents,
            tokenizer=self.tokenizer,
        )
        return self.generate_with_retry(
            prompts,
            task=task,
            first_pass_max_tokens=first_pass_max_tokens,
            retry_max_tokens=retry_max_tokens,
            selective_guided_retry=selective_guided_retry,
            length_sort=length_sort,
            block_counts=block_counts,
        )

    def close(self) -> None:
        if self.llm is not None:
            destroy_vllm_engine(self.llm)
            self.llm = None

    def __enter__(self) -> OfflineVLLMEngine:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _shard_length_balanced(
    items: Sequence[Any],
    num_workers: int,
    key_fn: Callable[[Any], int] = len,
) -> list[list[int]]:
    """Assign item indices using bounded-capacity greedy min-load balancing."""
    if num_workers <= 0:
        raise ValueError(f"num_workers must be >= 1, got {num_workers!r}")
    buckets: list[list[int]] = [[] for _ in range(num_workers)]
    if not items:
        return buckets
    weights = [int(key_fn(item)) for item in items]
    ranked = sorted(range(len(items)), key=lambda i: (weights[i], i), reverse=True)
    max_bucket = (len(items) + num_workers - 1) // num_workers
    loads = [0] * num_workers
    for orig_idx in ranked:
        worker = min(
            range(num_workers),
            key=lambda w: (len(buckets[w]) >= max_bucket, loads[w], w),
        )
        buckets[worker].append(orig_idx)
        loads[worker] += weights[orig_idx]
    return buckets


def _match_gpu_info(
    gpus: Sequence[GPUInfo],
    phys_id: int | str,
    fallback_idx: int,
) -> GPUInfo | None:
    if isinstance(phys_id, int) and not isinstance(phys_id, bool):
        for gpu in gpus:
            if gpu.index == phys_id:
                return gpu
    elif isinstance(phys_id, str) and phys_id.isdigit():
        target = int(phys_id)
        for gpu in gpus:
            if gpu.index == target:
                return gpu
    if 0 <= fallback_idx < len(gpus):
        return gpus[fallback_idx]
    return None


def _recv_from_worker(
    proc: Any,
    resp_q: Any,
    worker_label: Any,
    *,
    timeout_s: float | None = None,
    poll_s: float = 0.2,
) -> tuple[str, Any, Any]:
    """Receive one tuple from resp_q without deadlocking if the worker process dies."""
    deadline = (time.monotonic() + timeout_s) if timeout_s is not None else None
    step_s = max(0.01, float(poll_s))
    while True:
        wait_s = step_s
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out after {timeout_s:.1f}s waiting for DP worker {worker_label}"
                )
            wait_s = min(wait_s, remaining)
        try:
            return resp_q.get(timeout=wait_s)
        except queue.Empty:
            if not proc.is_alive():
                try:
                    return resp_q.get_nowait()
                except queue.Empty:
                    raise RuntimeError(
                        f"DP worker {worker_label} exited unexpectedly with exitcode {proc.exitcode}"
                    ) from None


def _drain_queue_nonblocking(q: Any, max_items: int = 1024) -> None:
    for _ in range(max_items):
        try:
            q.get_nowait()
        except Exception:
            break


def _dp_worker_loop(
    physical_gpu_id: int | str,
    stage_cfg: StageModelConfig,
    gpu_info: GPUInfo | None,
    req_queue: Any,
    resp_queue: Any,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(physical_gpu_id)
    engine: OfflineVLLMEngine | None = None
    try:
        try:
            gpus = [gpu_info] if gpu_info is not None else None
            engine = OfflineVLLMEngine(stage_cfg, gpus=gpus)
        except BaseException as exc:
            try:
                resp_queue.put(("error", physical_gpu_id, f"{type(exc).__name__}: {exc}"))
            except Exception:
                pass
            return

        resp_queue.put(("ready", physical_gpu_id, engine.init_metadata))
        while True:
            msg = req_queue.get()
            if msg is None:
                break
            if isinstance(msg, tuple) and len(msg) == 5 and msg[0] == "chat":
                _kind, batch_id, system_prompt, user_contents, kwargs = msg
                try:
                    outs = engine.generate_chat_with_retry(system_prompt, user_contents, **kwargs)
                    resp_queue.put(("result", batch_id, outs))
                except Exception as exc:
                    resp_queue.put(("error", batch_id, f"{type(exc).__name__}: {exc}"))
            else:
                batch_id, prompts, kwargs = msg
                try:
                    outs = engine.generate_with_retry(prompts, **kwargs)
                    resp_queue.put(("result", batch_id, outs))
                except Exception as exc:
                    resp_queue.put(("error", batch_id, f"{type(exc).__name__}: {exc}"))
    except (KeyboardInterrupt, SystemExit):
        return
    except BaseException as exc:
        try:
            resp_queue.put(("error", physical_gpu_id, f"{type(exc).__name__}: {exc}"))
        except Exception:
            pass
    finally:
        if engine is not None:
            engine.close()


class DataParallelOfflineEngine:
    """Multi-GPU data-parallel vLLM coordinator with isolated spawn workers or injected mocks."""

    def __init__(
        self,
        stage_cfg: StageModelConfig,
        *,
        gpu_ids: Sequence[int | str] | None = None,
        gpus: Sequence[GPUInfo] | None = None,
        llm_cls: Any | None = None,
        llm_factory: Callable[..., Any] | None = None,
        sampling_params_cls: Any | None = None,
        structured_outputs_cls: Any | None = None,
        guided_decoding_cls: Any | None = None,
        tokenizer: Any | None = None,
        worker_target: Callable[..., Any] | None = None,
        init_timeout_s: float = 600.0,
        poll_interval_s: float = 0.2,
        force_spawn: bool = False,
        wait_until_ready: bool = True,
    ) -> None:
        self.stage_cfg = stage_cfg
        self.gpus = list(gpus) if gpus is not None else detect_gpus()
        self.gpu_ids: list[int | str] = (
            list(gpu_ids) if gpu_ids is not None else get_physical_gpu_ids(gpus=self.gpus)
        )
        if not self.gpu_ids:
            self.gpu_ids = [0]

        self.tokenizer = tokenizer
        self._custom_worker_target = worker_target is not None
        self._in_process_engines: list[OfflineVLLMEngine] = []
        self._processes: list[Any] = []
        self._req_queues: list[Any] = []
        self._resp_queues: list[Any] = []
        self.worker_metadata: list[dict[str, Any]] = []
        self._next_batch_id: int = 0
        self._init_timeout_s = float(init_timeout_s)
        self._poll_interval_s = float(poll_interval_s)
        self._ready: bool = False
        self._close_lock = threading.Lock()

        use_in_process = (
            worker_target is None
            and (
                llm_cls is not None
                or llm_factory is not None
                or (len(self.gpu_ids) <= 1 and not force_spawn)
            )
        )
        if use_in_process:
            for idx, phys_id in enumerate(self.gpu_ids):
                matched_gpu = _match_gpu_info(self.gpus, phys_id, idx)
                worker_gpus = [matched_gpu] if matched_gpu is not None else self.gpus
                eng = OfflineVLLMEngine(
                    stage_cfg,
                    gpus=worker_gpus,
                    llm_cls=llm_cls,
                    llm_factory=llm_factory,
                    sampling_params_cls=sampling_params_cls,
                    structured_outputs_cls=structured_outputs_cls,
                    guided_decoding_cls=guided_decoding_cls,
                    tokenizer=tokenizer,
                )
                self._in_process_engines.append(eng)
                self.worker_metadata.append(eng.init_metadata)
            self._ready = True
        else:
            ctx = mp.get_context("spawn")
            target_fn = worker_target if worker_target is not None else _dp_worker_loop
            for idx, phys_id in enumerate(self.gpu_ids):
                req_q = ctx.Queue()
                resp_q = ctx.Queue()
                worker_gpu = _match_gpu_info(self.gpus, phys_id, idx)
                proc = ctx.Process(
                    target=target_fn,
                    args=(phys_id, stage_cfg, worker_gpu, req_q, resp_q),
                    daemon=False,
                )
                proc.start()
                self._processes.append(proc)
                self._req_queues.append(req_q)
                self._resp_queues.append(resp_q)

            if wait_until_ready:
                self.wait_ready()

    def wait_ready(self) -> None:
        """Wait until all spawned DP workers report ready (idempotent)."""
        with self._close_lock:
            if self._ready:
                return
            procs = list(self._processes)
            resp_queues = list(self._resp_queues)
            has_in_proc = bool(self._in_process_engines)
        if not procs:
            if has_in_proc:
                self._ready = True
                return
            raise RuntimeError("DataParallelOfflineEngine has been closed")
        try:
            for proc, resp_q, phys_id in zip(procs, resp_queues, self.gpu_ids):
                status, gid, payload = _recv_from_worker(
                    proc,
                    resp_q,
                    phys_id,
                    timeout_s=self._init_timeout_s,
                    poll_s=self._poll_interval_s,
                )
                if status != "ready":
                    raise RuntimeError(f"DP worker for GPU {gid} failed to initialize: {payload}")
                self.worker_metadata.append(payload)
            self._ready = True
        except BaseException:
            self.close()
            raise

    @property
    def num_workers(self) -> int:
        return len(self._in_process_engines) if self._in_process_engines else len(self._processes)

    def generate_with_retry(
        self,
        prompts: Sequence[str],
        *,
        task: str | None = None,
        first_pass_max_tokens: int | None = None,
        retry_max_tokens: int | None = None,
        selective_guided_retry: bool = True,
        length_sort: bool | None = None,
        block_counts: Sequence[int | None] | None = None,
    ) -> list[GenerationOutput]:
        """Shard prompts length-balanced across GPU workers and restore input order."""
        if not self._ready and self._processes:
            self.wait_ready()
        if not prompts:
            return []

        with self._close_lock:
            in_process_engines = list(self._in_process_engines)
            procs = list(self._processes)
            req_queues = list(self._req_queues)
            resp_queues = list(self._resp_queues)

        if in_process_engines and len(in_process_engines) == 1:
            return in_process_engines[0].generate_with_retry(
                prompts,
                task=task,
                first_pass_max_tokens=first_pass_max_tokens,
                retry_max_tokens=retry_max_tokens,
                selective_guided_retry=selective_guided_retry,
                length_sort=length_sort,
                block_counts=block_counts,
            )

        num_workers = len(in_process_engines) if in_process_engines else len(procs)
        if num_workers <= 0:
            raise RuntimeError("DataParallelOfflineEngine has been closed")

        buckets = _shard_length_balanced(prompts, num_workers)
        results: list[GenerationOutput | None] = [None] * len(prompts)

        if in_process_engines:
            for worker_idx, idxs in enumerate(buckets):
                if not idxs:
                    continue
                shard_prompts = [prompts[i] for i in idxs]
                shard_blocks = (
                    [block_counts[i] for i in idxs] if block_counts is not None else None
                )
                outs = in_process_engines[worker_idx].generate_with_retry(
                    shard_prompts,
                    task=task,
                    first_pass_max_tokens=first_pass_max_tokens,
                    retry_max_tokens=retry_max_tokens,
                    selective_guided_retry=selective_guided_retry,
                    length_sort=length_sort,
                    block_counts=shard_blocks,
                )
                if len(outs) != len(idxs):
                    raise RuntimeError(
                        f"DP worker {worker_idx} output count mismatch: expected {len(idxs)}, got {len(outs)}"
                    )
                for orig_idx, out in zip(idxs, outs):
                    results[orig_idx] = out
        else:
            active_workers: list[tuple[int, int, list[int]]] = []
            try:
                for worker_idx, idxs in enumerate(buckets):
                    if not idxs:
                        continue
                    shard_prompts = [prompts[i] for i in idxs]
                    shard_blocks = (
                        [block_counts[i] for i in idxs] if block_counts is not None else None
                    )
                    kwargs = {
                        "task": task,
                        "first_pass_max_tokens": first_pass_max_tokens,
                        "retry_max_tokens": retry_max_tokens,
                        "selective_guided_retry": selective_guided_retry,
                        "length_sort": length_sort,
                        "block_counts": shard_blocks,
                    }
                    batch_id = self._next_batch_id
                    self._next_batch_id += 1
                    req_queues[worker_idx].put((batch_id, shard_prompts, kwargs))
                    active_workers.append((worker_idx, batch_id, idxs))

                for worker_idx, expected_batch_id, idxs in active_workers:
                    status, wid, payload = _recv_from_worker(
                        procs[worker_idx],
                        resp_queues[worker_idx],
                        self.gpu_ids[worker_idx],
                        poll_s=self._poll_interval_s,
                    )
                    if status != "result":
                        raise RuntimeError(
                            f"DP worker {worker_idx} failed during generation: {payload}"
                        )
                    if wid != expected_batch_id:
                        raise RuntimeError(
                            f"DP worker {worker_idx} batch_id mismatch: expected {expected_batch_id}, got {wid}"
                        )
                    if not isinstance(payload, (list, tuple)) or len(payload) != len(idxs):
                        got_len = (
                            len(payload)
                            if isinstance(payload, (list, tuple))
                            else type(payload).__name__
                        )
                        raise RuntimeError(
                            f"DP worker {worker_idx} output count mismatch: expected {len(idxs)}, got {got_len}"
                        )
                    for orig_idx, out in zip(idxs, payload):
                        results[orig_idx] = out
            except BaseException:
                self.close()
                raise

        return [r for r in results if r is not None]

    def generate_chat_with_retry(
        self,
        system_prompt: str,
        user_contents: Sequence[str],
        *,
        task: str | None = None,
        first_pass_max_tokens: int | None = None,
        retry_max_tokens: int | None = None,
        selective_guided_retry: bool = True,
        length_sort: bool | None = None,
        block_counts: Sequence[int | None] | None = None,
    ) -> list[GenerationOutput]:
        """Shard chat inputs length-balanced across GPU workers and restore input order."""
        if not self._ready and self._processes:
            self.wait_ready()
        if not user_contents:
            return []

        if self._custom_worker_target:
            prompts = format_qwen3_chat_prompts_batch(
                system_prompt,
                user_contents,
                tokenizer=self.tokenizer,
            )
            return self.generate_with_retry(
                prompts,
                task=task,
                first_pass_max_tokens=first_pass_max_tokens,
                retry_max_tokens=retry_max_tokens,
                selective_guided_retry=selective_guided_retry,
                length_sort=length_sort,
                block_counts=block_counts,
            )

        with self._close_lock:
            in_process_engines = list(self._in_process_engines)
            procs = list(self._processes)
            req_queues = list(self._req_queues)
            resp_queues = list(self._resp_queues)

        if in_process_engines and len(in_process_engines) == 1:
            return in_process_engines[0].generate_chat_with_retry(
                system_prompt,
                user_contents,
                task=task,
                first_pass_max_tokens=first_pass_max_tokens,
                retry_max_tokens=retry_max_tokens,
                selective_guided_retry=selective_guided_retry,
                length_sort=length_sort,
                block_counts=block_counts,
            )

        num_workers = len(in_process_engines) if in_process_engines else len(procs)
        if num_workers <= 0:
            raise RuntimeError("DataParallelOfflineEngine has been closed")

        buckets = _shard_length_balanced(user_contents, num_workers, len)
        results: list[GenerationOutput | None] = [None] * len(user_contents)

        if in_process_engines:
            for worker_idx, idxs in enumerate(buckets):
                if not idxs:
                    continue
                shard_users = [user_contents[i] for i in idxs]
                shard_blocks = (
                    [block_counts[i] for i in idxs] if block_counts is not None else None
                )
                outs = in_process_engines[worker_idx].generate_chat_with_retry(
                    system_prompt,
                    shard_users,
                    task=task,
                    first_pass_max_tokens=first_pass_max_tokens,
                    retry_max_tokens=retry_max_tokens,
                    selective_guided_retry=selective_guided_retry,
                    length_sort=length_sort,
                    block_counts=shard_blocks,
                )
                if len(outs) != len(idxs):
                    raise RuntimeError(
                        f"DP worker {worker_idx} output count mismatch: expected {len(idxs)}, got {len(outs)}"
                    )
                for orig_idx, out in zip(idxs, outs):
                    results[orig_idx] = out
        else:
            active_workers: list[tuple[int, int, list[int]]] = []
            try:
                for worker_idx, idxs in enumerate(buckets):
                    if not idxs:
                        continue
                    shard_users = [user_contents[i] for i in idxs]
                    shard_blocks = (
                        [block_counts[i] for i in idxs] if block_counts is not None else None
                    )
                    kwargs = {
                        "task": task,
                        "first_pass_max_tokens": first_pass_max_tokens,
                        "retry_max_tokens": retry_max_tokens,
                        "selective_guided_retry": selective_guided_retry,
                        "length_sort": length_sort,
                        "block_counts": shard_blocks,
                    }
                    batch_id = self._next_batch_id
                    self._next_batch_id += 1
                    req_queues[worker_idx].put(
                        ("chat", batch_id, system_prompt, shard_users, kwargs)
                    )
                    active_workers.append((worker_idx, batch_id, idxs))

                for worker_idx, expected_batch_id, idxs in active_workers:
                    status, wid, payload = _recv_from_worker(
                        procs[worker_idx],
                        resp_queues[worker_idx],
                        self.gpu_ids[worker_idx],
                        poll_s=self._poll_interval_s,
                    )
                    if status != "result":
                        raise RuntimeError(
                            f"DP worker {worker_idx} failed during generation: {payload}"
                        )
                    if wid != expected_batch_id:
                        raise RuntimeError(
                            f"DP worker {worker_idx} batch_id mismatch: expected {expected_batch_id}, got {wid}"
                        )
                    if not isinstance(payload, (list, tuple)) or len(payload) != len(idxs):
                        got_len = (
                            len(payload)
                            if isinstance(payload, (list, tuple))
                            else type(payload).__name__
                        )
                        raise RuntimeError(
                            f"DP worker {worker_idx} output count mismatch: expected {len(idxs)}, got {got_len}"
                        )
                    for orig_idx, out in zip(idxs, payload):
                        results[orig_idx] = out
            except BaseException:
                self.close()
                raise

        return [r for r in results if r is not None]

    def close(self) -> None:
        with self._close_lock:
            self._ready = False
            for eng in self._in_process_engines:
                eng.close()
            self._in_process_engines.clear()

            for req_q in self._req_queues:
                try:
                    req_q.put_nowait(None)
                except Exception:
                    pass
            for resp_q in self._resp_queues:
                _drain_queue_nonblocking(resp_q)

            for idx, proc in enumerate(self._processes):
                try:
                    proc.join(timeout=5.0)
                    if idx < len(self._resp_queues):
                        _drain_queue_nonblocking(self._resp_queues[idx])
                    if proc.is_alive():
                        proc.terminate()
                        if idx < len(self._resp_queues):
                            _drain_queue_nonblocking(self._resp_queues[idx])
                        proc.join(timeout=5.0)
                    if proc.is_alive():
                        proc.kill()
                        proc.join(timeout=2.0)
                except Exception:
                    pass

            for resp_q in self._resp_queues:
                _drain_queue_nonblocking(resp_q)

            for q in (*self._req_queues, *self._resp_queues):
                try:
                    q.close()
                except Exception:
                    pass
                try:
                    q.cancel_join_thread()
                except Exception:
                    pass

            self._processes.clear()
            self._req_queues.clear()
            self._resp_queues.clear()

    def __enter__(self) -> DataParallelOfflineEngine:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
