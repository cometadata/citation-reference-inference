"""High-level Stage 1, Stage 2, and coupled end-to-end citation extraction pipelines."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import logging
from pathlib import Path
import time
from typing import Any, Iterable, Iterator, Sequence

from .config import PipelineConfig, StageModelConfig, load_config
from .gpu import (
    GPUInfo,
    detect_gpus,
    get_physical_gpu_ids,
    recommend_pipeline_gpu_split,
)
from .offline import DataParallelOfflineEngine, GenerationOutput
from .pdf_blocks import (
    VisualBlock,
    build_sliding_windows,
    extract_back_matter_blocks,
    extract_reference_strings_from_blocks,
    format_numbered_blocks,
    presplit_merged_reference,
    stitch_window_segmentations,
)
from .prompts import (
    CITATION_SYSTEM_PROMPT,
    format_qwen3_chat_prompt,
    get_segmentation_system_prompt,
    parse_citation_json,
    parse_segmentation_json,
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
        return asdict(self)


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
        return asdict(self)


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


def _load_tokenizer_optional(model_id: str) -> Any | None:
    try:
        from transformers import AutoTokenizer  # type: ignore

        return AutoTokenizer.from_pretrained(model_id)
    except Exception:
        return None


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

    if hasattr(engine, "generate_batch_with_retry"):
        pairs = [(system_prompt, u) for u in user_inputs]
        return engine.generate_batch_with_retry(
            pairs,
            task=stage_cfg.stage,
            first_pass_max_tokens=stage_cfg.first_pass_max_tokens,
            retry_max_tokens=stage_cfg.retry_max_tokens,
            temperature=stage_cfg.temperature,
            selective_guided_retry=selective_guided_retry,
            length_sort=stage_cfg.length_sort,
            block_counts=block_counts,
        )

    prompts = [
        format_qwen3_chat_prompt(system_prompt, u, tokenizer=tokenizer) for u in user_inputs
    ]
    return engine.generate_with_retry(
        prompts,
        task=stage_cfg.stage,
        first_pass_max_tokens=stage_cfg.first_pass_max_tokens,
        retry_max_tokens=stage_cfg.retry_max_tokens,
        selective_guided_retry=selective_guided_retry,
        length_sort=stage_cfg.length_sort,
        block_counts=block_counts,
    )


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
        if doc.blocks is not None:
            blocks = list(doc.blocks)
        elif doc.pdf_path is not None:
            blocks = extract_back_matter_blocks(doc.pdf_path, back_fraction=seg_cfg.back_fraction)
        else:
            blocks = []
        doc_blocks_list.append(blocks)

        windows = build_sliding_windows(
            blocks,
            max_window_tokens=effective_max_tokens,
            overlap_blocks=mit.sliding_window_overlap_blocks,
            tokenizer=tokenizer,
        )
        doc_windows_list.append(windows)
        for win_idx, win in enumerate(windows):
            flat_user_inputs.append(format_numbered_blocks(win))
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
            parsed, is_valid, errs = parse_segmentation_json(out.text, num_blocks=len(win))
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
        parsed, schema_ok, errors = parse_citation_json(out.text)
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
                errors=errors,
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

    tok = tokenizer
    if tok is None and cfg.execution.backend == "offline" and owns_runner:
        tok = _load_tokenizer_optional(cfg.segmentation.model_id)

    all_results: list[SegmentationResult] = []
    chunk_size = cfg.execution.pdf_chunk_size
    try:
        for lo in range(0, len(pending_docs), chunk_size):
            chunk = pending_docs[lo : lo + chunk_size]
            chunk_results = _segment_document_chunk(chunk, runner, cfg, tokenizer=tok)
            stats["num_docs"] += len(chunk_results)
            stats["total_references"] += sum(len(r.references) for r in chunk_results)
            if stats_out is not None:
                stats_out.update(stats)
            if return_results:
                all_results.extend(chunk_results)
            if ckpt is not None:
                for res in chunk_results:
                    ckpt.add_record(res.doc_id, res.to_dict())
    finally:
        if ckpt is not None:
            ckpt.flush()
        if owns_runner:
            _close_stage_runner(runner, proc)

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
        nonlocal runner, proc, tok, runner_ready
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
        if tok is None and cfg.execution.backend == "offline":
            tok = _load_tokenizer_optional(cfg.citation.model_id)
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

    both_injected = seg_engine is not None and parse_engine is not None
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

    use_split_gpu_pools = both_auto_local and len(gpu_ids) >= 2
    keep_both_warm = (
        both_injected
        or not both_auto_local
        or use_split_gpu_pools
        or cfg.execution.dual_resident
    )

    active_seg = seg_engine
    active_parse = parse_engine
    seg_proc = None
    parse_proc = None
    owns_seg = False
    owns_parse = False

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

    try:
        if keep_both_warm:
            seg_gpu_ids: Sequence[int | str] | None = None
            parse_gpu_ids: Sequence[int | str] | None = None
            seg_gpus: Sequence[GPUInfo] | None = gpus if seg_auto_local else []
            parse_gpus: Sequence[GPUInfo] | None = gpus if parse_auto_local else []
            if use_split_gpu_pools:
                seg_idxs, _parse_idxs = recommend_pipeline_gpu_split(len(gpu_ids), gpus or None)
                seg_n = len(seg_idxs)
                seg_gpu_ids = gpu_ids[:seg_n]
                parse_gpu_ids = gpu_ids[seg_n:]
                if gpus:
                    seg_gpus = gpus[:seg_n]
                    parse_gpus = gpus[seg_n:]
            else:
                if seg_auto_local:
                    seg_gpu_ids = gpu_ids or [0]
                if parse_auto_local:
                    parse_gpu_ids = gpu_ids or [0]

            co_resident = cfg.execution.dual_resident and both_auto_local and not use_split_gpu_pools

            if active_seg is None:
                active_seg, seg_proc = _create_stage_runner(
                    cfg.segmentation,
                    cfg,
                    base_url=cfg.execution.seg_base_url,
                    gpu_ids=seg_gpu_ids,
                    gpus=seg_gpus,
                    default_port=8100,
                    dual_resident=co_resident,
                )
                owns_seg = True
            if active_parse is None:
                active_parse, parse_proc = _create_stage_runner(
                    cfg.citation,
                    cfg,
                    base_url=cfg.execution.parse_base_url,
                    gpu_ids=parse_gpu_ids,
                    gpus=parse_gpus,
                    default_port=8101,
                    dual_resident=co_resident,
                )
                owns_parse = True

            s_tok = seg_tokenizer or (
                _load_tokenizer_optional(cfg.segmentation.model_id)
                if owns_seg and cfg.execution.backend == "offline"
                else None
            )
            p_tok = parse_tokenizer or (
                _load_tokenizer_optional(cfg.citation.model_id)
                if owns_parse and cfg.execution.backend == "offline"
                else None
            )

            for lo in range(0, len(pending_docs), chunk_size):
                chunk = pending_docs[lo : lo + chunk_size]
                seg_results = _segment_document_chunk(chunk, active_seg, cfg, tokenizer=s_tok)
                cit_inputs = _expand_presplit_citations(
                    _build_citation_inputs_from_seg(seg_results),
                    cfg.mitigations.presplit_merged_refs,
                )
                parsed_results = _parse_citation_inputs_batched(
                    cit_inputs,
                    active_parse,
                    cfg,
                    tokenizer=p_tok,
                )
                doc_results = _assemble_doc_results(seg_results, parsed_results)
                _record_doc_results(doc_results)
        else:
            # Single-GPU time-sliced mode (offline or auto-launched server):
            # free Stage 1 VRAM cleanly before starting Stage 2 for each chunk.
            single_gpu_ids = gpu_ids[:1] if gpu_ids else [0]
            single_gpus = gpus[:1] if gpus else []
            for lo in range(0, len(pending_docs), chunk_size):
                chunk = pending_docs[lo : lo + chunk_size]

                local_seg = active_seg
                local_seg_proc = None
                created_seg = local_seg is None
                if created_seg:
                    local_seg, local_seg_proc = _create_stage_runner(
                        cfg.segmentation,
                        cfg,
                        base_url=cfg.execution.seg_base_url,
                        gpu_ids=single_gpu_ids if seg_auto_local else None,
                        gpus=single_gpus if seg_auto_local else [],
                        default_port=8100,
                    )
                s_tok = seg_tokenizer or (
                    _load_tokenizer_optional(cfg.segmentation.model_id)
                    if created_seg and cfg.execution.backend == "offline"
                    else None
                )
                try:
                    seg_results = _segment_document_chunk(chunk, local_seg, cfg, tokenizer=s_tok)
                finally:
                    if created_seg:
                        _close_stage_runner(local_seg, local_seg_proc)

                cit_inputs = _expand_presplit_citations(
                    _build_citation_inputs_from_seg(seg_results),
                    cfg.mitigations.presplit_merged_refs,
                )
                if cit_inputs:
                    local_parse = active_parse
                    local_parse_proc = None
                    created_parse = local_parse is None
                    if created_parse:
                        local_parse, local_parse_proc = _create_stage_runner(
                            cfg.citation,
                            cfg,
                            base_url=cfg.execution.parse_base_url,
                            gpu_ids=single_gpu_ids if parse_auto_local else None,
                            gpus=single_gpus if parse_auto_local else [],
                            default_port=8101,
                        )
                    p_tok = parse_tokenizer or (
                        _load_tokenizer_optional(cfg.citation.model_id)
                        if created_parse and cfg.execution.backend == "offline"
                        else None
                    )
                    try:
                        parsed_results = _parse_citation_inputs_batched(
                            cit_inputs,
                            local_parse,
                            cfg,
                            tokenizer=p_tok,
                        )
                    finally:
                        if created_parse:
                            _close_stage_runner(local_parse, local_parse_proc)
                else:
                    parsed_results = []

                doc_results = _assemble_doc_results(seg_results, parsed_results)
                _record_doc_results(doc_results)
    finally:
        if ckpt is not None:
            ckpt.flush()
        if owns_seg:
            _close_stage_runner(active_seg, seg_proc)
        if owns_parse:
            _close_stage_runner(active_parse, parse_proc)

    if hf_repo and ckpt is not None:
        ckpt.push_to_hub(hf_repo, private=private, token=hf_token)

    return all_doc_results
