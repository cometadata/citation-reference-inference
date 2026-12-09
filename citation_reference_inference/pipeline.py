"""High-level Stage 1, Stage 2, and coupled end-to-end citation extraction pipelines."""

from __future__ import annotations

from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
import copy
from dataclasses import dataclass, field
from enum import Enum
import logging
import multiprocessing as mp
import os
from pathlib import Path
import threading
import time
from typing import Any, Iterable, Iterator, Sequence

from .config import PipelineConfig, StageModelConfig, load_config
from .gpu import (
    GPUInfo,
    detect_gpus,
    get_physical_gpu_ids,
    recommend_pipeline_gpu_split,
)
from .offline import DataParallelOfflineEngine, GenerationOutput, get_cached_parse
from .pdf_blocks import (
    VisualBlock,
    _extract_back_matter_task,
    build_sliding_windows_with_text,
    extract_back_matter_blocks,
    extract_reference_strings_from_blocks,
    presplit_merged_reference,
    stitch_window_segmentations,
)
from .prompts import (
    CITATION_SYSTEM_PROMPT,
    _is_valid_citation_dict,
    format_qwen3_chat_prompts_batch,
    get_segmentation_system_prompt,
)
from .server import (
    OpenAIVLLMClient,
    launch_vllm_server,
    shutdown_server,
    wait_for_server,
)
from .storage import (
    CitationInput,
    DocumentInput,
    ShardCheckpointManager,
    iter_citation_inputs,
    load_citation_inputs,
    load_pdf_inputs,
)

logger = logging.getLogger(__name__)

_DEFAULT_EXTRACT_BACK_MATTER = extract_back_matter_blocks


class _PipelineMode(Enum):
    INJECTED_OR_EXTERNAL = "injected_or_external"
    SINGLE_GPU_CO_RESIDENT = "single_gpu_co_resident"
    SPLIT_GPU_PIPELINE = "split_gpu_pipeline"
    SINGLE_GPU_TWO_PHASE = "single_gpu_two_phase"


def _clone_parsed_citation(parsed: dict[str, Any]) -> dict[str, Any]:
    if _is_valid_citation_dict(parsed):
        authors = parsed["authors"]
        return {
            **parsed,
            "authors": [dict(a) for a in authors],
        }
    return copy.deepcopy(parsed)


@dataclass
class SegmentationResult:
    """Stage 1 reference segmentation output for one PDF or block document."""

    doc_id: str
    source_path: str | None
    num_blocks: int
    num_windows: int
    start: int | None
    end: int | None
    ref_starts: list[int]
    references: list[dict[str, Any]]
    valid_json: bool
    retried_guided: bool = False
    raw_outputs: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "source_path": self.source_path,
            "num_blocks": self.num_blocks,
            "num_windows": self.num_windows,
            "start": self.start,
            "end": self.end,
            "ref_starts": list(self.ref_starts),
            "references": [dict(ref) for ref in self.references],
            "valid_json": self.valid_json,
            "retried_guided": self.retried_guided,
            "raw_outputs": list(self.raw_outputs),
            "errors": list(self.errors),
            "elapsed_s": self.elapsed_s,
        }


@dataclass
class ParsedCitationResult:
    """Stage 2 structured JATS citation parse output for one raw reference string."""

    citation_id: str
    raw_citation: str
    parsed: dict[str, Any] | None
    raw_output: str
    valid_json: bool
    schema_valid: bool
    retried_guided: bool = False
    finish_reason: str = "stop"
    output_tokens: int = 0
    errors: list[str] = field(default_factory=list)
    doc_id: str | None = None
    ref_index: int | None = None
    split_subindex: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "citation_id": self.citation_id,
            "raw_citation": self.raw_citation,
            "parsed": _clone_parsed_citation(self.parsed) if self.parsed is not None else None,
            "raw_output": self.raw_output,
            "valid_json": self.valid_json,
            "schema_valid": self.schema_valid,
            "retried_guided": self.retried_guided,
            "finish_reason": self.finish_reason,
            "output_tokens": self.output_tokens,
            "errors": list(self.errors),
            "doc_id": self.doc_id,
            "ref_index": self.ref_index,
            "split_subindex": self.split_subindex,
            "metadata": dict(self.metadata),
        }


@dataclass
class DocumentPipelineResult:
    """Coupled Stage 1 + Stage 2 output for one scholarly document."""

    doc_id: str
    source_path: str | None
    segmentation: SegmentationResult
    citations: list[ParsedCitationResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "source_path": self.source_path,
            "segmentation": self.segmentation.to_dict(),
            "citations": [c.to_dict() for c in self.citations],
        }


class DocCompletionStream:
    """Track per-doc expected citation counts and emit completed docs in monotonic order."""

    def __init__(
        self,
        seg_results: Sequence[SegmentationResult],
        expanded_cit_inputs: Sequence[tuple[CitationInput, int | None]],
    ) -> None:
        self._seg_results: list[SegmentationResult | None] = list(seg_results)
        self._remaining: list[int] = [0] * len(seg_results)
        self._collected: list[list[ParsedCitationResult]] = [[] for _ in seg_results]
        self._next_emit: int = 0
        self._first_ordinal: dict[str, int] = {}
        for idx, seg in enumerate(seg_results):
            self._first_ordinal.setdefault(seg.doc_id, idx)
        for item, _sub in expanded_cit_inputs:
            ordinal = self._resolve_ordinal(item.metadata, item.metadata.get("doc_id"))
            if ordinal is not None:
                self._remaining[ordinal] += 1

    def _resolve_ordinal(self, metadata: dict[str, Any], doc_id: Any) -> int | None:
        ordinal = metadata.get("_doc_ordinal")
        if isinstance(ordinal, int) and not isinstance(ordinal, bool):
            if 0 <= ordinal < len(self._seg_results):
                seg = self._seg_results[ordinal]
                if seg is not None and (doc_id is None or seg.doc_id == str(doc_id)):
                    return ordinal
        if doc_id is not None:
            return self._first_ordinal.get(str(doc_id))
        return None

    def drain_ready(self) -> list[DocumentPipelineResult]:
        emitted: list[DocumentPipelineResult] = []
        n = len(self._seg_results)
        while self._next_emit < n and self._remaining[self._next_emit] == 0:
            idx = self._next_emit
            seg = self._seg_results[idx]
            if seg is None:
                self._next_emit += 1
                continue
            cits = self._collected[idx]
            self._seg_results[idx] = None
            self._collected[idx] = []
            emitted.append(
                DocumentPipelineResult(
                    doc_id=seg.doc_id,
                    source_path=seg.source_path,
                    segmentation=seg,
                    citations=cits,
                )
            )
            self._next_emit += 1
        return emitted

    def absorb_batch(
        self,
        parsed_batch: Sequence[ParsedCitationResult],
    ) -> list[DocumentPipelineResult]:
        for parsed in parsed_batch:
            ordinal = self._resolve_ordinal(parsed.metadata, parsed.doc_id)
            if ordinal is None:
                continue
            self._collected[ordinal].append(parsed)
            if self._remaining[ordinal] > 0:
                self._remaining[ordinal] -= 1
        return self.drain_ready()


def _resolve_pdf_workers(cfg: PipelineConfig) -> int:
    if cfg.execution.pdf_workers is not None:
        return cfg.execution.pdf_workers
    return min(16, max(1, (os.cpu_count() or 1) - 1))


def _create_stage0_pool(
    docs: Sequence[DocumentInput],
    cfg: PipelineConfig,
) -> ProcessPoolExecutor | None:
    if extract_back_matter_blocks is not _DEFAULT_EXTRACT_BACK_MATTER:
        return None
    pdf_workers = _resolve_pdf_workers(cfg)
    if pdf_workers <= 1:
        return None
    pdf_count = sum(1 for doc in docs if doc.blocks is None and doc.pdf_path is not None)
    if pdf_count < 4:
        return None
    return ProcessPoolExecutor(
        max_workers=min(pdf_workers, pdf_count),
        mp_context=mp.get_context("spawn"),
    )


def _submit_stage0_chunk(
    docs: Sequence[DocumentInput],
    back_fraction: float,
    pool: ProcessPoolExecutor,
) -> list[list[VisualBlock] | Future[list[VisualBlock]]]:
    handles: list[list[VisualBlock] | Future[list[VisualBlock]]] = []
    for doc in docs:
        if doc.blocks is not None:
            handles.append(list(doc.blocks))
        elif doc.pdf_path is not None:
            handles.append(
                pool.submit(_extract_back_matter_task, (str(doc.pdf_path), back_fraction))
            )
        else:
            handles.append([])
    return handles


def _resolve_stage0_chunk(
    handles: Sequence[list[VisualBlock] | Future[list[VisualBlock]]],
) -> list[list[VisualBlock]]:
    return [h.result() if isinstance(h, Future) else h for h in handles]


def _close_stage0_pool(pool: ProcessPoolExecutor | None, *, wait: bool = True) -> None:
    if pool is None:
        return
    try:
        pool.shutdown(wait=wait, cancel_futures=True)
    except Exception:
        pass


def _select_pipeline_mode(
    *,
    both_auto_local: bool,
    num_gpu_ids: int,
    dual_resident: bool,
) -> _PipelineMode:
    if not both_auto_local:
        return _PipelineMode.INJECTED_OR_EXTERNAL
    if num_gpu_ids >= 2:
        return _PipelineMode.SPLIT_GPU_PIPELINE
    if dual_resident:
        return _PipelineMode.SINGLE_GPU_CO_RESIDENT
    return _PipelineMode.SINGLE_GPU_TWO_PHASE


def _run_stage_generation(
    engine: Any,
    system_prompt: str,
    user_inputs: Sequence[str],
    stage_cfg: StageModelConfig,
    *,
    selective_guided_retry: bool,
    tokenizer: Any | None = None,
    block_counts: Sequence[int | None] | None = None,
) -> list[GenerationOutput]:
    if not user_inputs:
        return []

    active_inputs: Sequence[str] = user_inputs
    active_block_counts: Sequence[int | None] | None = block_counts
    index_map: list[int] | None = None

    if stage_cfg.temperature == 0.0 and len(user_inputs) > 1:
        unique_inputs: list[str] = []
        unique_block_counts: list[int | None] | None = [] if block_counts is not None else None
        seen: dict[Any, int] = {}
        mapped: list[int] = []
        if block_counts is not None:
            for text, bc in zip(user_inputs, block_counts):
                key: Any = (text, bc)
                u_idx = seen.get(key)
                if u_idx is None:
                    u_idx = len(unique_inputs)
                    seen[key] = u_idx
                    unique_inputs.append(text)
                    assert unique_block_counts is not None
                    unique_block_counts.append(bc)
                mapped.append(u_idx)
        else:
            for text in user_inputs:
                u_idx = seen.get(text)
                if u_idx is None:
                    u_idx = len(unique_inputs)
                    seen[text] = u_idx
                    unique_inputs.append(text)
                mapped.append(u_idx)
        if len(unique_inputs) < len(user_inputs):
            active_inputs = unique_inputs
            active_block_counts = unique_block_counts
            index_map = mapped

    if hasattr(engine, "generate_batch_with_retry"):
        pairs = [(system_prompt, u) for u in active_inputs]
        outputs = engine.generate_batch_with_retry(
            pairs,
            task=stage_cfg.stage,
            first_pass_max_tokens=stage_cfg.first_pass_max_tokens,
            retry_max_tokens=stage_cfg.retry_max_tokens,
            temperature=stage_cfg.temperature,
            selective_guided_retry=selective_guided_retry,
            length_sort=stage_cfg.length_sort,
            block_counts=active_block_counts,
        )
    elif tokenizer is None and hasattr(engine, "generate_chat_with_retry"):
        outputs = engine.generate_chat_with_retry(
            system_prompt,
            active_inputs,
            task=stage_cfg.stage,
            first_pass_max_tokens=stage_cfg.first_pass_max_tokens,
            retry_max_tokens=stage_cfg.retry_max_tokens,
            selective_guided_retry=selective_guided_retry,
            length_sort=stage_cfg.length_sort,
            block_counts=active_block_counts,
        )
    else:
        prompts = format_qwen3_chat_prompts_batch(
            system_prompt,
            active_inputs,
            tokenizer=tokenizer,
        )
        outputs = engine.generate_with_retry(
            prompts,
            task=stage_cfg.stage,
            first_pass_max_tokens=stage_cfg.first_pass_max_tokens,
            retry_max_tokens=stage_cfg.retry_max_tokens,
            selective_guided_retry=selective_guided_retry,
            length_sort=stage_cfg.length_sort,
            block_counts=active_block_counts,
        )

    if index_map is not None:
        return [outputs[i] for i in index_map]
    return outputs


def _create_stage_runner(
    stage_cfg: StageModelConfig,
    cfg: PipelineConfig,
    *,
    base_url: str | None = None,
    gpu_ids: Sequence[int | str] | None = None,
    gpus: Sequence[GPUInfo] | None = None,
    default_port: int = 8000,
    dual_resident: bool = False,
) -> tuple[Any, Any | None]:
    """Create either an HTTP server client (auto-launching if needed) or offline vLLM engine."""
    effective_cfg = stage_cfg
    if dual_resident and effective_cfg.gpu_memory_utilization is None:
        effective_cfg = effective_cfg.with_overrides(gpu_memory_utilization=0.42)

    if cfg.execution.backend == "server":
        proc = None
        target_url = base_url
        if not target_url:
            proc = launch_vllm_server(
                effective_cfg,
                port=default_port,
                host="127.0.0.1",
                gpu_ids=gpu_ids,
                gpus=gpus,
            )
            target_url = f"http://127.0.0.1:{default_port}"
            try:
                wait_for_server(f"{target_url}/health", timeout_s=300.0, proc=proc)
            except Exception:
                shutdown_server(proc)
                raise

        client = OpenAIVLLMClient(
            target_url,
            effective_cfg.model_id,
            api_key=cfg.execution.api_key,
            max_concurrency=cfg.execution.max_concurrency,
            timeout_s=cfg.execution.request_timeout_s,
            max_retries=cfg.execution.max_retries,
        )
        return client, proc

    engine = DataParallelOfflineEngine(
        effective_cfg,
        gpu_ids=gpu_ids,
        gpus=gpus,
    )
    return engine, None


def _close_stage_runner(runner: Any | None, proc: Any | None) -> None:
    if runner is not None and hasattr(runner, "close"):
        try:
            runner.close()
        except Exception:
            pass
    if proc is not None:
        shutdown_server(proc)


def _segment_document_chunk(
    docs: Sequence[DocumentInput],
    seg_engine: Any,
    cfg: PipelineConfig,
    *,
    tokenizer: Any | None = None,
    preextracted_blocks: Sequence[list[VisualBlock]] | None = None,
) -> list[SegmentationResult]:
    t0 = time.perf_counter()
    seg_cfg = cfg.segmentation
    mit = cfg.mitigations
    sys_prompt = get_segmentation_system_prompt(seg_cfg.prompt_variant)

    doc_blocks_list: list[list[VisualBlock]] = []
    doc_windows_list: list[list[list[VisualBlock]]] = []
    flat_user_inputs: list[str] = []
    flat_block_counts: list[int | None] = []
    flat_map: list[tuple[int, int]] = []

    effective_max_tokens = min(
        mit.sliding_window_max_tokens,
        max(512, seg_cfg.max_model_len - seg_cfg.retry_max_tokens - 64),
    )

    for doc_idx, doc in enumerate(docs):
        if preextracted_blocks is not None:
            blocks = preextracted_blocks[doc_idx]
        elif doc.blocks is not None:
            blocks = list(doc.blocks)
        elif doc.pdf_path is not None:
            blocks = extract_back_matter_blocks(doc.pdf_path, back_fraction=seg_cfg.back_fraction)
        else:
            blocks = []
        doc_blocks_list.append(blocks)

        windows, window_texts = build_sliding_windows_with_text(
            blocks,
            max_window_tokens=effective_max_tokens,
            overlap_blocks=mit.sliding_window_overlap_blocks,
            tokenizer=tokenizer,
        )
        doc_windows_list.append(windows)
        for win_idx, (win, win_text) in enumerate(zip(windows, window_texts)):
            flat_user_inputs.append(win_text)
            flat_block_counts.append(len(win))
            flat_map.append((doc_idx, win_idx))

    gen_outputs = _run_stage_generation(
        seg_engine,
        sys_prompt,
        flat_user_inputs,
        seg_cfg,
        selective_guided_retry=mit.selective_guided_retry,
        tokenizer=tokenizer,
        block_counts=flat_block_counts,
    )

    per_doc_outputs: list[list[GenerationOutput]] = [
        [GenerationOutput(text="") for _ in windows] for windows in doc_windows_list
    ]
    for (doc_idx, win_idx), out in zip(flat_map, gen_outputs):
        per_doc_outputs[doc_idx][win_idx] = out

    chunk_elapsed = time.perf_counter() - t0
    per_doc_elapsed = round(chunk_elapsed / len(docs), 4) if docs else 0.0

    results: list[SegmentationResult] = []
    for doc_idx, doc in enumerate(docs):
        blocks = doc_blocks_list[doc_idx]
        windows = doc_windows_list[doc_idx]
        win_outs = per_doc_outputs[doc_idx]

        if not blocks or not windows:
            results.append(
                SegmentationResult(
                    doc_id=doc.doc_id,
                    source_path=str(doc.pdf_path) if doc.pdf_path is not None else None,
                    num_blocks=len(blocks),
                    num_windows=0,
                    start=None,
                    end=None,
                    ref_starts=[],
                    references=[],
                    valid_json=True,
                    elapsed_s=per_doc_elapsed,
                )
            )
            continue

        parsed_windows: list[dict[str, Any] | None] = []
        all_valid = True
        any_retried = False
        raw_texts: list[str] = []
        all_errors: list[str] = []

        for win, out in zip(windows, win_outs):
            raw_texts.append(out.text)
            any_retried = any_retried or out.retried_guided
            parsed, is_valid, errs = get_cached_parse(
                out,
                task="segmentation",
                num_blocks=len(win),
            )
            if parsed is None or not is_valid:
                all_valid = False
                all_errors.extend(errs)
            parsed_windows.append(parsed)

        stitched = stitch_window_segmentations(windows, parsed_windows)
        references = extract_reference_strings_from_blocks(
            blocks,
            stitched,
            skip_running_headers=mit.skip_running_headers,
        )

        results.append(
            SegmentationResult(
                doc_id=doc.doc_id,
                source_path=str(doc.pdf_path) if doc.pdf_path is not None else None,
                num_blocks=len(blocks),
                num_windows=len(windows),
                start=stitched["start"],
                end=stitched["end"],
                ref_starts=stitched["ref_starts"],
                references=references,
                valid_json=all_valid,
                retried_guided=any_retried,
                raw_outputs=raw_texts,
                errors=all_errors,
                elapsed_s=per_doc_elapsed,
            )
        )

    return results


def _iter_expanded_presplit_citations(
    citations: Iterable[CitationInput],
    presplit_merged: bool,
) -> Iterator[tuple[CitationInput, int | None]]:
    """Stream conservatively split merged reference strings without pre-allocating the full list."""
    for item in citations:
        if presplit_merged:
            parts = presplit_merged_reference(item.raw_citation)
            if len(parts) > 1:
                for sub_i, part in enumerate(parts):
                    yield (
                        CitationInput(
                            citation_id=f"{item.citation_id}__part{sub_i}",
                            raw_citation=part,
                            metadata=dict(item.metadata),
                        ),
                        sub_i,
                    )
            elif parts:
                yield (
                    CitationInput(
                        citation_id=item.citation_id,
                        raw_citation=parts[0],
                        metadata=dict(item.metadata),
                    ),
                    None,
                )
        else:
            yield (item, None)


def _expand_presplit_citations(
    citations: Sequence[CitationInput],
    presplit_merged: bool,
) -> list[tuple[CitationInput, int | None]]:
    """Expand merged reference strings conservatively before checkpoint filtering and inference."""
    return list(_iter_expanded_presplit_citations(citations, presplit_merged))


def _parse_citation_batch(
    citations: Sequence[tuple[CitationInput, int | None]],
    parse_engine: Any,
    cfg: PipelineConfig,
    *,
    tokenizer: Any | None = None,
) -> list[ParsedCitationResult]:
    if not citations:
        return []

    cit_cfg = cfg.citation
    mit = cfg.mitigations

    raw_texts = [item.raw_citation for item, _sub in citations]
    gen_outputs = _run_stage_generation(
        parse_engine,
        CITATION_SYSTEM_PROMPT,
        raw_texts,
        cit_cfg,
        selective_guided_retry=mit.selective_guided_retry,
        tokenizer=tokenizer,
    )

    results: list[ParsedCitationResult] = []
    for (item, sub_idx), out in zip(citations, gen_outputs):
        parsed_raw, schema_ok, errors = get_cached_parse(out, task="citation")
        parsed = _clone_parsed_citation(parsed_raw) if parsed_raw is not None else None
        doc_id = item.metadata.get("doc_id")
        ref_index = item.metadata.get("ref_index")
        results.append(
            ParsedCitationResult(
                citation_id=item.citation_id,
                raw_citation=item.raw_citation,
                parsed=parsed,
                raw_output=out.text,
                valid_json=parsed is not None,
                schema_valid=schema_ok,
                retried_guided=out.retried_guided,
                finish_reason=out.finish_reason,
                output_tokens=out.output_tokens,
                errors=list(errors),
                doc_id=str(doc_id) if doc_id is not None else None,
                ref_index=int(ref_index) if ref_index is not None else None,
                split_subindex=sub_idx,
                metadata=dict(item.metadata),
            )
        )
    return results


def segment_references(
    source: str | Path | DocumentInput | Sequence[str | Path | DocumentInput | dict[str, Any]],
    *,
    config: PipelineConfig | None = None,
    output_dir: str | Path | None = None,
    backend: str | None = None,
    base_url: str | None = None,
    precision: str | None = None,
    model_id: str | None = None,
    window_max_tokens: int | None = None,
    overlap_blocks: int | None = None,
    back_fraction: float | None = None,
    selective_guided_retry: bool | None = None,
    shard_size: int | None = None,
    resume: bool | None = None,
    write_parquet: bool | None = None,
    return_results: bool = True,
    stats_out: dict[str, int] | None = None,
    engine: Any | None = None,
    tokenizer: Any | None = None,
    checkpoint_manager: ShardCheckpointManager | None = None,
) -> list[SegmentationResult]:
    """Run Stage 1 reference segmentation over PDFs or visual block inputs."""
    cfg = config if config is not None else load_config("default_pipeline")
    cfg = cfg.with_overrides(
        backend=backend,
        precision=precision,
        seg_model_id=model_id,
        sliding_window_max_tokens=window_max_tokens,
        sliding_window_overlap_blocks=overlap_blocks,
        selective_guided_retry=selective_guided_retry,
        shard_size=shard_size,
        resume=resume,
        write_parquet=write_parquet,
    )
    if back_fraction is not None:
        cfg = cfg.with_overrides(segmentation={"back_fraction": back_fraction})

    stats = {"num_docs": 0, "total_references": 0}
    if stats_out is not None:
        stats_out.update(stats)

    docs = load_pdf_inputs(source)
    ckpt = checkpoint_manager
    owns_ckpt = False
    if ckpt is None and output_dir is not None:
        ckpt = ShardCheckpointManager(
            output_dir,
            shard_size=cfg.execution.shard_size,
            resume=cfg.execution.resume,
            write_parquet=cfg.execution.write_parquet,
            id_field="doc_id",
        )
        owns_ckpt = True

    pending_docs = [d for d in docs if ckpt is None or not ckpt.is_completed(d.doc_id)]
    if not pending_docs:
        if owns_ckpt and ckpt is not None:
            ckpt.flush()
        return []

    runner = engine
    proc = None
    owns_runner = runner is None
    all_results: list[SegmentationResult] = []
    chunk_size = cfg.execution.pdf_chunk_size
    chunks = [pending_docs[lo : lo + chunk_size] for lo in range(0, len(pending_docs), chunk_size)]
    pdf_pool = _create_stage0_pool(pending_docs, cfg)
    completed_normally = False

    try:
        curr_handles = (
            _submit_stage0_chunk(chunks[0], cfg.segmentation.back_fraction, pdf_pool)
            if pdf_pool is not None
            else None
        )
        if owns_runner:
            resolved_base_url = base_url or cfg.execution.seg_base_url
            needs_local_gpu = cfg.execution.backend == "offline" or (
                cfg.execution.backend == "server" and not resolved_base_url
            )
            gpus = detect_gpus() if needs_local_gpu else []
            gpu_ids = get_physical_gpu_ids(gpus=gpus) if needs_local_gpu else None
            runner, proc = _create_stage_runner(
                cfg.segmentation,
                cfg,
                base_url=resolved_base_url,
                gpu_ids=gpu_ids,
                gpus=gpus,
                default_port=8100,
            )

        for chunk_idx, chunk in enumerate(chunks):
            pre_blocks = _resolve_stage0_chunk(curr_handles) if curr_handles is not None else None
            curr_handles = (
                _submit_stage0_chunk(chunks[chunk_idx + 1], cfg.segmentation.back_fraction, pdf_pool)
                if (pdf_pool is not None and chunk_idx + 1 < len(chunks))
                else None
            )
            chunk_results = _segment_document_chunk(
                chunk,
                runner,
                cfg,
                tokenizer=tokenizer,
                preextracted_blocks=pre_blocks,
            )
            stats["num_docs"] += len(chunk_results)
            stats["total_references"] += sum(len(r.references) for r in chunk_results)
            if stats_out is not None:
                stats_out.update(stats)
            if return_results:
                all_results.extend(chunk_results)
            if ckpt is not None:
                for res in chunk_results:
                    ckpt.add_record(res.doc_id, res.to_dict())
        completed_normally = True
    finally:
        try:
            if ckpt is not None:
                ckpt.flush()
        finally:
            if owns_runner and runner is not None:
                _close_stage_runner(runner, proc)
            _close_stage0_pool(pdf_pool, wait=completed_normally)

    return all_results


def parse_citations(
    source: str | Path | CitationInput | Sequence[str | CitationInput | dict[str, Any]],
    *,
    config: PipelineConfig | None = None,
    output_dir: str | Path | None = None,
    backend: str | None = None,
    base_url: str | None = None,
    precision: str | None = None,
    model_id: str | None = None,
    presplit_merged: bool | None = None,
    selective_guided_retry: bool | None = None,
    split: str = "train",
    column: str = "raw_citation",
    id_column: str = "id",
    shard_size: int | None = None,
    batch_size: int | None = None,
    resume: bool | None = None,
    write_parquet: bool | None = None,
    return_results: bool = True,
    stats_out: dict[str, int] | None = None,
    engine: Any | None = None,
    tokenizer: Any | None = None,
    checkpoint_manager: ShardCheckpointManager | None = None,
) -> list[ParsedCitationResult]:
    """Run Stage 2 multilingual citation parsing over strings, files, or HF datasets."""
    cfg = config if config is not None else load_config("default_pipeline")
    cfg = cfg.with_overrides(
        backend=backend,
        precision=precision,
        citation_model_id=model_id,
        presplit_merged_refs=presplit_merged,
        selective_guided_retry=selective_guided_retry,
        shard_size=shard_size,
        batch_size=batch_size,
        resume=resume,
        write_parquet=write_parquet,
    )

    stats = {"num_citations": 0, "schema_valid": 0, "valid_json": 0}
    if stats_out is not None:
        stats_out.update(stats)

    raw_iter = iter_citation_inputs(source, split=split, column=column, id_column=id_column)

    ckpt = checkpoint_manager
    if ckpt is None and output_dir is not None:
        ckpt = ShardCheckpointManager(
            output_dir,
            shard_size=cfg.execution.shard_size,
            resume=cfg.execution.resume,
            write_parquet=cfg.execution.write_parquet,
            id_field="citation_id",
        )

    runner = engine
    proc = None
    owns_runner = runner is None
    tok = tokenizer
    runner_ready = runner is not None

    def _ensure_runner() -> None:
        nonlocal runner, proc, runner_ready
        if runner_ready:
            return
        resolved_base_url = base_url or cfg.execution.parse_base_url
        needs_local_gpu = cfg.execution.backend == "offline" or (
            cfg.execution.backend == "server" and not resolved_base_url
        )
        gpus = detect_gpus() if needs_local_gpu else []
        gpu_ids = get_physical_gpu_ids(gpus=gpus) if needs_local_gpu else None
        runner, proc = _create_stage_runner(
            cfg.citation,
            cfg,
            base_url=resolved_base_url,
            gpu_ids=gpu_ids,
            gpus=gpus,
            default_port=8101,
        )
        runner_ready = True

    all_results: list[ParsedCitationResult] = []
    batch_limit = cfg.execution.batch_size
    batch_buf: list[tuple[CitationInput, int | None]] = []

    def _run_batch(batch: list[tuple[CitationInput, int | None]]) -> None:
        if not batch:
            return
        _ensure_runner()
        batch_results = _parse_citation_batch(batch, runner, cfg, tokenizer=tok)
        stats["num_citations"] += len(batch_results)
        stats["schema_valid"] += sum(1 for r in batch_results if r.schema_valid)
        stats["valid_json"] += sum(1 for r in batch_results if r.valid_json)
        if stats_out is not None:
            stats_out.update(stats)
        if return_results:
            all_results.extend(batch_results)
        if ckpt is not None:
            for res in batch_results:
                ckpt.add_record(res.citation_id, res.to_dict())

    try:
        for pair in _iter_expanded_presplit_citations(raw_iter, cfg.mitigations.presplit_merged_refs):
            if ckpt is not None and ckpt.is_completed(pair[0].citation_id):
                continue
            batch_buf.append(pair)
            if len(batch_buf) >= batch_limit:
                _run_batch(batch_buf)
                batch_buf = []
        if batch_buf:
            _run_batch(batch_buf)
            batch_buf = []
    finally:
        if ckpt is not None:
            ckpt.flush()
        if owns_runner and runner is not None:
            _close_stage_runner(runner, proc)

    return all_results


def _build_citation_inputs_from_seg(seg_results: Sequence[SegmentationResult]) -> list[CitationInput]:
    inputs: list[CitationInput] = []
    for doc_idx, seg in enumerate(seg_results):
        for ref in seg.references:
            ref_idx = int(ref["ref_index"])
            inputs.append(
                CitationInput(
                    citation_id=f"{seg.doc_id}::ref_{ref_idx:04d}",
                    raw_citation=str(ref["raw_citation"]),
                    metadata={
                        "doc_id": seg.doc_id,
                        "_doc_ordinal": doc_idx,
                        "ref_index": ref_idx,
                        "block_start": ref.get("block_start"),
                        "block_end": ref.get("block_end"),
                    },
                )
            )
    return inputs


def _assemble_doc_results(
    seg_results: Sequence[SegmentationResult],
    parsed_results: Sequence[ParsedCitationResult],
) -> list[DocumentPipelineResult]:
    by_key: dict[tuple[int, str], list[ParsedCitationResult]] = {
        (doc_idx, seg.doc_id): [] for doc_idx, seg in enumerate(seg_results)
    }
    first_ordinal: dict[str, int] = {}
    for doc_idx, seg in enumerate(seg_results):
        first_ordinal.setdefault(seg.doc_id, doc_idx)

    for parsed in parsed_results:
        if parsed.doc_id is None:
            continue
        ordinal = parsed.metadata.get("_doc_ordinal")
        if isinstance(ordinal, int) and not isinstance(ordinal, bool):
            key = (ordinal, parsed.doc_id)
            if key in by_key:
                by_key[key].append(parsed)
                continue
        fallback_ord = first_ordinal.get(parsed.doc_id)
        if fallback_ord is not None:
            by_key[(fallback_ord, parsed.doc_id)].append(parsed)

    return [
        DocumentPipelineResult(
            doc_id=seg.doc_id,
            source_path=seg.source_path,
            segmentation=seg,
            citations=by_key.get((doc_idx, seg.doc_id), []),
        )
        for doc_idx, seg in enumerate(seg_results)
    ]


def _parse_citation_inputs_batched(
    cit_inputs: Sequence[tuple[CitationInput, int | None]],
    parse_engine: Any,
    cfg: PipelineConfig,
    *,
    tokenizer: Any | None = None,
) -> list[ParsedCitationResult]:
    if not cit_inputs:
        return []
    batch_limit = cfg.execution.batch_size
    if len(cit_inputs) <= batch_limit:
        return _parse_citation_batch(cit_inputs, parse_engine, cfg, tokenizer=tokenizer)
    parsed: list[ParsedCitationResult] = []
    for lo in range(0, len(cit_inputs), batch_limit):
        parsed.extend(
            _parse_citation_batch(
                cit_inputs[lo : lo + batch_limit],
                parse_engine,
                cfg,
                tokenizer=tokenizer,
            )
        )
    return parsed


def run_pipeline(
    source: str | Path | DocumentInput | Sequence[str | Path | DocumentInput | dict[str, Any]],
    *,
    config: PipelineConfig | None = None,
    output_dir: str | Path | None = None,
    hf_repo: str | None = None,
    private: bool = True,
    hf_token: str | None = None,
    backend: str | None = None,
    seg_base_url: str | None = None,
    parse_base_url: str | None = None,
    precision: str | None = None,
    seg_model_id: str | None = None,
    citation_model_id: str | None = None,
    pdf_chunk_size: int | None = None,
    super_chunk_docs: int | None = None,
    shard_size: int | None = None,
    batch_size: int | None = None,
    dual_resident: bool | None = None,
    presplit_merged: bool | None = None,
    selective_guided_retry: bool | None = None,
    window_max_tokens: int | None = None,
    overlap_blocks: int | None = None,
    resume: bool | None = None,
    write_parquet: bool | None = None,
    return_results: bool = True,
    stats_out: dict[str, int] | None = None,
    seg_engine: Any | None = None,
    parse_engine: Any | None = None,
    seg_tokenizer: Any | None = None,
    parse_tokenizer: Any | None = None,
    checkpoint_manager: ShardCheckpointManager | None = None,
) -> list[DocumentPipelineResult]:
    """Run coupled Stage 0 (PyMuPDF) -> Stage 1 (segmentation) -> Stage 2 (citation parsing)."""
    cfg = config if config is not None else load_config("default_pipeline")
    cfg = cfg.with_overrides(
        backend=backend,
        precision=precision,
        seg_model_id=seg_model_id,
        citation_model_id=citation_model_id,
        pdf_chunk_size=pdf_chunk_size,
        super_chunk_docs=super_chunk_docs,
        shard_size=shard_size,
        batch_size=batch_size,
        dual_resident=dual_resident,
        presplit_merged_refs=presplit_merged,
        selective_guided_retry=selective_guided_retry,
        sliding_window_max_tokens=window_max_tokens,
        sliding_window_overlap_blocks=overlap_blocks,
        seg_base_url=seg_base_url,
        parse_base_url=parse_base_url,
        resume=resume,
        write_parquet=write_parquet,
    )

    stats = {"num_docs": 0, "total_citations": 0, "total_references": 0}
    if stats_out is not None:
        stats_out.update(stats)

    docs = load_pdf_inputs(source)
    ckpt = checkpoint_manager
    if ckpt is None and output_dir is not None:
        ckpt = ShardCheckpointManager(
            output_dir,
            shard_size=cfg.execution.shard_size,
            resume=cfg.execution.resume,
            write_parquet=cfg.execution.write_parquet,
            id_field="doc_id",
        )

    pending_docs = [d for d in docs if ckpt is None or not ckpt.is_completed(d.doc_id)]
    if not pending_docs:
        if ckpt is not None:
            ckpt.flush()
            if hf_repo:
                ckpt.push_to_hub(hf_repo, private=private, token=hf_token)
        return []

    chunk_size = cfg.execution.pdf_chunk_size
    all_doc_results: list[DocumentPipelineResult] = []

    seg_auto_local = seg_engine is None and (
        cfg.execution.backend == "offline" or not cfg.execution.seg_base_url
    )
    parse_auto_local = parse_engine is None and (
        cfg.execution.backend == "offline" or not cfg.execution.parse_base_url
    )
    both_auto_local = seg_auto_local and parse_auto_local
    needs_local_gpu = seg_auto_local or parse_auto_local

    gpus: list[GPUInfo] = []
    gpu_ids: list[int | str] = []
    if needs_local_gpu:
        gpus = detect_gpus()
        gpu_ids = get_physical_gpu_ids(gpus=gpus)

    mode = _select_pipeline_mode(
        both_auto_local=both_auto_local,
        num_gpu_ids=len(gpu_ids),
        dual_resident=cfg.execution.dual_resident,
    )

    active_seg = seg_engine
    active_parse = parse_engine
    seg_proc = None
    parse_proc = None
    owns_seg = False
    owns_parse = False
    s1_executor: ThreadPoolExecutor | None = None
    s1_cancel = threading.Event()
    pdf_pool = _create_stage0_pool(pending_docs, cfg)
    completed_normally = False

    def _record_doc_results(doc_results: list[DocumentPipelineResult]) -> None:
        stats["num_docs"] += len(doc_results)
        stats["total_citations"] += sum(len(d.citations) for d in doc_results)
        stats["total_references"] += sum(len(d.segmentation.references) for d in doc_results)
        if stats_out is not None:
            stats_out.update(stats)
        if return_results:
            all_doc_results.extend(doc_results)
        if ckpt is not None:
            for dres in doc_results:
                ckpt.add_record(
                    dres.doc_id,
                    dres.to_dict(),
                    weight=max(1, len(dres.citations)),
                )

    def _run_sequential_chunks(
        chunks: Sequence[Sequence[DocumentInput]],
        initial_s0_handles: list[list[VisualBlock] | Future[list[VisualBlock]]] | None,
    ) -> None:
        curr_handles = initial_s0_handles
        for idx, chunk in enumerate(chunks):
            pre_blocks = _resolve_stage0_chunk(curr_handles) if curr_handles is not None else None
            curr_handles = (
                _submit_stage0_chunk(chunks[idx + 1], cfg.segmentation.back_fraction, pdf_pool)
                if (pdf_pool is not None and idx + 1 < len(chunks))
                else None
            )
            seg_results = _segment_document_chunk(
                chunk,
                active_seg,
                cfg,
                tokenizer=seg_tokenizer,
                preextracted_blocks=pre_blocks,
            )
            cit_inputs = _expand_presplit_citations(
                _build_citation_inputs_from_seg(seg_results),
                cfg.mitigations.presplit_merged_refs,
            )
            parsed_results = _parse_citation_inputs_batched(
                cit_inputs,
                active_parse,
                cfg,
                tokenizer=parse_tokenizer,
            )
            doc_results = _assemble_doc_results(seg_results, parsed_results)
            _record_doc_results(doc_results)

    try:
        if mode is _PipelineMode.SINGLE_GPU_TWO_PHASE:
            single_gpu_ids = gpu_ids[:1] if gpu_ids else [0]
            single_gpus = gpus[:1] if gpus else []
            super_size = max(chunk_size, cfg.execution.super_chunk_docs)
            batch_limit = cfg.execution.batch_size

            for s_lo in range(0, len(pending_docs), super_size):
                super_docs = pending_docs[s_lo : s_lo + super_size]
                sub_chunks = [
                    super_docs[c_lo : c_lo + chunk_size]
                    for c_lo in range(0, len(super_docs), chunk_size)
                ]

                curr_handles = (
                    _submit_stage0_chunk(sub_chunks[0], cfg.segmentation.back_fraction, pdf_pool)
                    if pdf_pool is not None
                    else None
                )
                local_seg, local_seg_proc = _create_stage_runner(
                    cfg.segmentation,
                    cfg,
                    base_url=cfg.execution.seg_base_url,
                    gpu_ids=single_gpu_ids,
                    gpus=single_gpus,
                    default_port=8100,
                )
                super_seg_results: list[SegmentationResult] = []
                try:
                    for c_idx, chunk in enumerate(sub_chunks):
                        pre_blocks = (
                            _resolve_stage0_chunk(curr_handles)
                            if curr_handles is not None
                            else None
                        )
                        curr_handles = (
                            _submit_stage0_chunk(
                                sub_chunks[c_idx + 1],
                                cfg.segmentation.back_fraction,
                                pdf_pool,
                            )
                            if (pdf_pool is not None and c_idx + 1 < len(sub_chunks))
                            else None
                        )
                        super_seg_results.extend(
                            _segment_document_chunk(
                                chunk,
                                local_seg,
                                cfg,
                                tokenizer=seg_tokenizer,
                                preextracted_blocks=pre_blocks,
                            )
                        )
                finally:
                    _close_stage_runner(local_seg, local_seg_proc)

                expanded_cits = _expand_presplit_citations(
                    _build_citation_inputs_from_seg(super_seg_results),
                    cfg.mitigations.presplit_merged_refs,
                )
                stream = DocCompletionStream(super_seg_results, expanded_cits)
                if not expanded_cits:
                    ready_docs = stream.drain_ready()
                    if ready_docs:
                        _record_doc_results(ready_docs)
                    continue

                local_parse, local_parse_proc = _create_stage_runner(
                    cfg.citation,
                    cfg,
                    base_url=cfg.execution.parse_base_url,
                    gpu_ids=single_gpu_ids,
                    gpus=single_gpus,
                    default_port=8101,
                )
                try:
                    for lo_c in range(0, len(expanded_cits), batch_limit):
                        parsed_batch = _parse_citation_batch(
                            expanded_cits[lo_c : lo_c + batch_limit],
                            local_parse,
                            cfg,
                            tokenizer=parse_tokenizer,
                        )
                        ready_docs = stream.absorb_batch(parsed_batch)
                        if ready_docs:
                            _record_doc_results(ready_docs)
                    remaining_docs = stream.drain_ready()
                    if remaining_docs:
                        _record_doc_results(remaining_docs)
                finally:
                    _close_stage_runner(local_parse, local_parse_proc)

        elif mode is _PipelineMode.SPLIT_GPU_PIPELINE:
            chunks = [
                pending_docs[lo : lo + chunk_size]
                for lo in range(0, len(pending_docs), chunk_size)
            ]
            seg_idxs, _parse_idxs = recommend_pipeline_gpu_split(len(gpu_ids), gpus or None)
            seg_n = len(seg_idxs)
            seg_gpu_ids: Sequence[int | str] = gpu_ids[:seg_n]
            parse_gpu_ids: Sequence[int | str] = gpu_ids[seg_n:]
            seg_gpus: Sequence[GPUInfo] = gpus[:seg_n] if gpus else []
            parse_gpus: Sequence[GPUInfo] = gpus[seg_n:] if gpus else []

            curr_s0_handles = (
                _submit_stage0_chunk(chunks[0], cfg.segmentation.back_fraction, pdf_pool)
                if pdf_pool is not None
                else None
            )

            if cfg.execution.backend == "offline":
                active_seg = DataParallelOfflineEngine(
                    cfg.segmentation,
                    gpu_ids=seg_gpu_ids,
                    gpus=seg_gpus,
                    force_spawn=True,
                    wait_until_ready=False,
                )
                owns_seg = True
                active_parse = DataParallelOfflineEngine(
                    cfg.citation,
                    gpu_ids=parse_gpu_ids,
                    gpus=parse_gpus,
                    force_spawn=True,
                    wait_until_ready=False,
                )
                owns_parse = True
                active_seg.wait_ready()
                active_parse.wait_ready()
            else:
                active_seg, seg_proc = _create_stage_runner(
                    cfg.segmentation,
                    cfg,
                    base_url=cfg.execution.seg_base_url,
                    gpu_ids=seg_gpu_ids,
                    gpus=seg_gpus,
                    default_port=8100,
                )
                owns_seg = True
                active_parse, parse_proc = _create_stage_runner(
                    cfg.citation,
                    cfg,
                    base_url=cfg.execution.parse_base_url,
                    gpu_ids=parse_gpu_ids,
                    gpus=parse_gpus,
                    default_port=8101,
                )
                owns_parse = True

            if len(chunks) == 1:
                _run_sequential_chunks(chunks, curr_s0_handles)
            else:
                def _run_s1_for_chunk(
                    chunk_docs: Sequence[DocumentInput],
                    s0_handles: Sequence[list[VisualBlock] | Future[list[VisualBlock]]] | None,
                ) -> list[SegmentationResult]:
                    if s1_cancel.is_set():
                        return []
                    pre_blocks = (
                        _resolve_stage0_chunk(s0_handles) if s0_handles is not None else None
                    )
                    if s1_cancel.is_set():
                        return []
                    return _segment_document_chunk(
                        chunk_docs,
                        active_seg,
                        cfg,
                        tokenizer=seg_tokenizer,
                        preextracted_blocks=pre_blocks,
                    )

                s1_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stage1-seg")
                s1_future: Future[list[SegmentationResult]] = s1_executor.submit(
                    _run_s1_for_chunk,
                    chunks[0],
                    curr_s0_handles,
                )
                next_s0_handles = (
                    _submit_stage0_chunk(chunks[1], cfg.segmentation.back_fraction, pdf_pool)
                    if pdf_pool is not None
                    else None
                )

                for idx in range(len(chunks)):
                    seg_results = s1_future.result()
                    if idx + 1 < len(chunks):
                        s1_future = s1_executor.submit(
                            _run_s1_for_chunk,
                            chunks[idx + 1],
                            next_s0_handles,
                        )
                        next_s0_handles = (
                            _submit_stage0_chunk(
                                chunks[idx + 2],
                                cfg.segmentation.back_fraction,
                                pdf_pool,
                            )
                            if (pdf_pool is not None and idx + 2 < len(chunks))
                            else None
                        )

                    cit_inputs = _expand_presplit_citations(
                        _build_citation_inputs_from_seg(seg_results),
                        cfg.mitigations.presplit_merged_refs,
                    )
                    parsed_results = _parse_citation_inputs_batched(
                        cit_inputs,
                        active_parse,
                        cfg,
                        tokenizer=parse_tokenizer,
                    )
                    doc_results = _assemble_doc_results(seg_results, parsed_results)
                    _record_doc_results(doc_results)

        elif mode is _PipelineMode.SINGLE_GPU_CO_RESIDENT:
            chunks = [
                pending_docs[lo : lo + chunk_size]
                for lo in range(0, len(pending_docs), chunk_size)
            ]
            single_gpu_ids = gpu_ids[:1] if gpu_ids else [0]
            single_gpus = gpus[:1] if gpus else []
            initial_handles = (
                _submit_stage0_chunk(chunks[0], cfg.segmentation.back_fraction, pdf_pool)
                if pdf_pool is not None
                else None
            )
            active_seg, seg_proc = _create_stage_runner(
                cfg.segmentation,
                cfg,
                base_url=cfg.execution.seg_base_url,
                gpu_ids=single_gpu_ids,
                gpus=single_gpus,
                default_port=8100,
                dual_resident=True,
            )
            owns_seg = True
            active_parse, parse_proc = _create_stage_runner(
                cfg.citation,
                cfg,
                base_url=cfg.execution.parse_base_url,
                gpu_ids=single_gpu_ids,
                gpus=single_gpus,
                default_port=8101,
                dual_resident=True,
            )
            owns_parse = True
            _run_sequential_chunks(chunks, initial_handles)

        else:
            chunks = [
                pending_docs[lo : lo + chunk_size]
                for lo in range(0, len(pending_docs), chunk_size)
            ]
            initial_handles = (
                _submit_stage0_chunk(chunks[0], cfg.segmentation.back_fraction, pdf_pool)
                if pdf_pool is not None
                else None
            )
            if active_seg is None:
                active_seg, seg_proc = _create_stage_runner(
                    cfg.segmentation,
                    cfg,
                    base_url=cfg.execution.seg_base_url,
                    gpu_ids=(gpu_ids or [0]) if seg_auto_local else None,
                    gpus=gpus if seg_auto_local else [],
                    default_port=8100,
                )
                owns_seg = True
            if active_parse is None:
                active_parse, parse_proc = _create_stage_runner(
                    cfg.citation,
                    cfg,
                    base_url=cfg.execution.parse_base_url,
                    gpu_ids=(gpu_ids or [0]) if parse_auto_local else None,
                    gpus=gpus if parse_auto_local else [],
                    default_port=8101,
                )
                owns_parse = True
            _run_sequential_chunks(chunks, initial_handles)

        completed_normally = True
    finally:
        try:
            if ckpt is not None:
                ckpt.flush()
        finally:
            s1_cancel.set()
            if owns_seg:
                _close_stage_runner(active_seg, seg_proc)
            if owns_parse:
                _close_stage_runner(active_parse, parse_proc)
            if s1_executor is not None:
                s1_executor.shutdown(wait=True, cancel_futures=True)
            _close_stage0_pool(pdf_pool, wait=completed_normally)

    if hf_repo and ckpt is not None:
        ckpt.push_to_hub(hf_repo, private=private, token=hf_token)

    return all_doc_results
