#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pymupdf>=1.24.0",
#   "huggingface-hub>=0.25.0",
#   "datasets>=3.0.0",
#   "pyarrow>=12.0.0",
#   "requests>=2.31.0",
#   "openai>=1.40.0",
#   "pyyaml>=6.0",
#   "orjson>=3.9.0",
#   "vllm>=0.16.0",
#   "transformers>=4.48.0",
#   "citation-reference-inference @ git+https://github.com/cometadata/citation-reference-inference.git",
# ]
# ///
"""Self-contained Hugging Face Jobs runner with SIGTERM shard flushing and RSS monitoring."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import resource
import signal
import sys
from typing import Any, Mapping

# Allow direct execution via `python citation_reference_inference/hf_jobs/hf_job_runner.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from citation_reference_inference.config import load_config
from citation_reference_inference.eval.runner import run_evaluation
from citation_reference_inference.pipeline import (
    parse_citations,
    run_pipeline,
    segment_references,
)
from citation_reference_inference.storage import ShardCheckpointManager

logger = logging.getLogger(__name__)

_ACTIVE_CHECKPOINT: ShardCheckpointManager | None = None
_SHUTDOWN_REQUESTED = False
_TERMINATION_SIGNUM: int | None = None


def get_rss_mb() -> float:
    """Return current or peak resident set size in MiB across Linux and macOS."""
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(int(parts[1]) / 1024.0, 2)
        except Exception:
            pass
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports KiB.
    if sys.platform == "darwin":
        return round(usage / (1024.0 * 1024.0), 2)
    return round(usage / 1024.0, 2)


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "y", "on")


def _parse_optional_bool(raw: str | None) -> bool | None:
    if raw is None or not raw.strip():
        return None
    return raw.strip().lower() in ("1", "true", "yes", "y", "on")


def _handle_termination(signum: int, _frame: Any) -> None:
    """Async-signal-safe termination handler avoiding logging locks and re-entrant flushes."""
    global _SHUTDOWN_REQUESTED, _TERMINATION_SIGNUM
    _SHUTDOWN_REQUESTED = True
    _TERMINATION_SIGNUM = signum

    msg = f"[hf_job_runner] Received signal {signum}; initiating clean checkpoint flush.\n".encode(
        "ascii",
        errors="ignore",
    )
    try:
        fd = sys.stderr.fileno()
        os.write(fd, msg)
    except (AttributeError, OSError, ValueError):
        pass

    ckpt = _ACTIVE_CHECKPOINT
    if ckpt is not None and ckpt.in_flush:
        ckpt.request_deferred_exit(128 + signum)
        return

    raise SystemExit(128 + signum)


def _install_signal_handlers() -> None:
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _handle_termination)
        except (ValueError, OSError):
            pass


def run_from_env(
    env: Mapping[str, str] | None = None,
    *,
    install_signals: bool = True,
    seg_engine: Any | None = None,
    parse_engine: Any | None = None,
) -> dict[str, Any]:
    """Read HF Job environment variables, run the selected task, and return a JSON summary."""
    global _ACTIVE_CHECKPOINT, _SHUTDOWN_REQUESTED, _TERMINATION_SIGNUM
    _SHUTDOWN_REQUESTED = False
    _TERMINATION_SIGNUM = None
    if install_signals:
        _install_signal_handlers()

    cfg_env = os.environ if env is None else env
    task = cfg_env.get("TASK", "pipeline").strip().lower()
    input_source = cfg_env.get("INPUT_SOURCE", "").strip()
    output_dir = Path(cfg_env.get("OUTPUT_DIR", "/tmp/citation_ref_output").strip())
    hf_repo_id = cfg_env.get("HF_REPO_ID", "").strip() or None
    hf_token = cfg_env.get("HF_TOKEN") or cfg_env.get("HUGGING_FACE_HUB_TOKEN")
    private = _parse_bool(cfg_env.get("PRIVATE"), default=True)
    backend = cfg_env.get("BACKEND", "offline").strip().lower()
    precision = cfg_env.get("PRECISION", "auto").strip().lower()
    batch_size_raw = cfg_env.get("BATCH_SIZE", "").strip()
    batch_size = int(batch_size_raw) if batch_size_raw else None
    pdf_chunk_raw = cfg_env.get("PDF_CHUNK_SIZE", "").strip()
    pdf_chunk_size = int(pdf_chunk_raw) if pdf_chunk_raw else None
    super_chunk_raw = cfg_env.get("SUPER_CHUNK_DOCS", "").strip()
    super_chunk_docs = int(super_chunk_raw) if super_chunk_raw else None
    shard_size = int(cfg_env.get("SHARD_SIZE", "50000").strip())
    write_parquet = _parse_bool(cfg_env.get("WRITE_PARQUET"), default=False)
    eval_dataset_dir = cfg_env.get("EVAL_DATASET_DIR", "").strip() or None
    no_resume = _parse_bool(cfg_env.get("NO_RESUME"), default=False)
    dual_resident = _parse_optional_bool(cfg_env.get("DUAL_RESIDENT"))
    presplit_merged = _parse_optional_bool(cfg_env.get("PRESPLIT_MERGED"))
    seg_base_url = cfg_env.get("SEG_BASE_URL", "").strip() or None
    parse_base_url = cfg_env.get("PARSE_BASE_URL", "").strip() or None
    config_name = cfg_env.get("CONFIG_PATH", "default_pipeline").strip()

    logger.info(
        "Starting task=%s backend=%s precision=%s shard_size=%d batch_size=%s resume=%s RSS=%.1f MiB",
        task,
        backend,
        precision,
        shard_size,
        batch_size,
        not no_resume,
        get_rss_mb(),
    )

    cfg = load_config(config_name)
    output_dir.mkdir(parents=True, exist_ok=True)

    if task == "eval":
        eval_task = cfg_env.get("EVAL_TASK", "verify-dataset").strip()
        splits = [
            s.strip()
            for s in cfg_env.get("EVAL_SPLITS", "ojs_test,pmc_test,ojs_uncertain").split(",")
            if s.strip()
        ]
        report = run_evaluation(
            task=eval_task,
            dataset_dir=eval_dataset_dir,
            splits=splits,
            config=cfg,
            backend=backend,
            seg_base_url=seg_base_url,
            parse_base_url=parse_base_url,
            precision=precision,
            output_path=output_dir / "eval_report.json",
            seg_engine=seg_engine,
            parse_engine=parse_engine,
        )
        logger.info("Completed eval task=%s RSS=%.1f MiB", eval_task, get_rss_mb())
        return report

    if not input_source:
        raise ValueError(f"INPUT_SOURCE environment variable is required for TASK={task!r}")

    id_field = "citation_id" if task == "parse" else "doc_id"
    ckpt = ShardCheckpointManager(
        output_dir,
        shard_size=shard_size,
        resume=not no_resume,
        write_parquet=write_parquet,
        id_field=id_field,
    )
    _ACTIVE_CHECKPOINT = ckpt
    stats: dict[str, int] = {}
    try:
        if task == "segment":
            seg_chunk = pdf_chunk_size if pdf_chunk_size is not None else batch_size
            seg_cfg = cfg.with_overrides(pdf_chunk_size=seg_chunk) if seg_chunk is not None else cfg
            segment_references(
                input_source,
                config=seg_cfg,
                backend=backend,
                base_url=seg_base_url,
                precision=precision,
                shard_size=shard_size,
                resume=not no_resume,
                write_parquet=write_parquet,
                return_results=False,
                stats_out=stats,
                engine=seg_engine,
                checkpoint_manager=ckpt,
            )
            summary: dict[str, Any] = {
                "task": "segment",
                "num_docs": stats.get("num_docs", 0),
                "total_references": stats.get("total_references", 0),
                "output_dir": str(output_dir),
                "rss_mb": get_rss_mb(),
            }
        elif task == "parse":
            parse_citations(
                input_source,
                config=cfg,
                backend=backend,
                base_url=parse_base_url,
                precision=precision,
                presplit_merged=presplit_merged,
                shard_size=shard_size,
                batch_size=batch_size,
                resume=not no_resume,
                write_parquet=write_parquet,
                return_results=False,
                stats_out=stats,
                engine=parse_engine,
                checkpoint_manager=ckpt,
            )
            summary = {
                "task": "parse",
                "num_citations": stats.get("num_citations", 0),
                "schema_valid": stats.get("schema_valid", 0),
                "output_dir": str(output_dir),
                "rss_mb": get_rss_mb(),
            }
        elif task == "pipeline":
            run_pipeline(
                input_source,
                config=cfg,
                backend=backend,
                seg_base_url=seg_base_url,
                parse_base_url=parse_base_url,
                precision=precision,
                pdf_chunk_size=pdf_chunk_size,
                super_chunk_docs=super_chunk_docs,
                batch_size=batch_size,
                shard_size=shard_size,
                dual_resident=dual_resident,
                presplit_merged=presplit_merged,
                resume=not no_resume,
                write_parquet=write_parquet,
                return_results=False,
                stats_out=stats,
                seg_engine=seg_engine,
                parse_engine=parse_engine,
                checkpoint_manager=ckpt,
            )
            summary = {
                "task": "pipeline",
                "num_docs": stats.get("num_docs", 0),
                "total_citations": stats.get("total_citations", 0),
                "output_dir": str(output_dir),
                "rss_mb": get_rss_mb(),
            }
        else:
            raise ValueError(f"Unsupported TASK={task!r}; expected segment, parse, pipeline, or eval")

        ckpt.flush()
        if hf_repo_id:
            upload_url = ckpt.push_to_hub(hf_repo_id, private=private, token=hf_token)
            summary["hf_repo_id"] = hf_repo_id
            summary["upload_url"] = upload_url
    finally:
        try:
            flushed = ckpt.flush()
            if _SHUTDOWN_REQUESTED:
                logger.warning(
                    "Flushed checkpoint on termination signal %s (shard=%s, RSS=%.1f MiB)",
                    _TERMINATION_SIGNUM,
                    flushed,
                    get_rss_mb(),
                )
        finally:
            _ACTIVE_CHECKPOINT = None

    logger.info("Finished task=%s RSS=%.1f MiB", task, get_rss_mb())
    return summary


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    summary = run_from_env()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
