"""Command-line interface for segment, parse, pipeline, and eval workflows."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

from .config import load_config
from .eval.runner import run_evaluation
from .pipeline import parse_citations, run_pipeline, segment_references


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI parser with segment, parse, pipeline, and eval subcommands."""
    parser = argparse.ArgumentParser(
        prog="citation-ref",
        description=(
            "Multilingual scholarly reference segmentation and JATS citation parsing via vLLM."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. segment
    p_seg = sub.add_parser(
        "segment",
        help="Run Stage 1 reference segmentation on PDFs or visual block JSONL files.",
    )
    p_seg.add_argument("source", help="PDF file, directory of PDFs, JSONL blocks file, or HF dataset URI.")
    p_seg.add_argument("--output", help="Output directory for shards or .jsonl/.json file path.")
    p_seg.add_argument("--config", default="default_pipeline", help="Bundled config name or YAML file path.")
    p_seg.add_argument("--backend", choices=("offline", "server"), default=None, help="Inference backend.")
    p_seg.add_argument("--base-url", default=None, help="OpenAI-compatible vLLM server base URL.")
    p_seg.add_argument("--precision", choices=("auto", "fp8", "bf16"), default=None, help="Precision mode.")
    p_seg.add_argument("--model", default=None, help="Override Stage 1 model ID or local path.")
    p_seg.add_argument("--window-max-tokens", type=int, default=None, help="Sliding-window token ceiling.")
    p_seg.add_argument("--overlap-blocks", type=int, default=None, help="Sliding-window block overlap.")
    p_seg.add_argument("--back-fraction", type=float, default=None, help="Back page fraction extracted from PDFs.")
    p_seg.add_argument("--no-guided-retry", action="store_true", help="Disable Pass-2 guided JSON retry.")
    p_seg.add_argument("--shard-size", type=int, default=None, help="Records per output shard.")
    p_seg.add_argument("--parquet", action="store_true", default=None, help="Also write Parquet shard mirrors.")
    p_seg.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint.json in output dir.")
    p_seg.add_argument("--json", action="store_true", dest="as_json", help="Print full JSON results to stdout.")

    # 2. parse
    p_parse = sub.add_parser(
        "parse",
        help="Run Stage 2 multilingual JATS citation parsing on raw reference strings.",
    )
    p_parse.add_argument(
        "source",
        help="Raw citation string, .txt/.jsonl/.json/.parquet file, or HF dataset URI.",
    )
    p_parse.add_argument("--output", help="Output directory for shards or .jsonl/.json file path.")
    p_parse.add_argument("--config", default="default_pipeline", help="Bundled config name or YAML file path.")
    p_parse.add_argument("--backend", choices=("offline", "server"), default=None, help="Inference backend.")
    p_parse.add_argument("--base-url", default=None, help="OpenAI-compatible vLLM server base URL.")
    p_parse.add_argument("--precision", choices=("auto", "fp8", "bf16"), default=None, help="Precision mode.")
    p_parse.add_argument("--model", default=None, help="Override Stage 2 model ID or local path.")
    p_parse.add_argument("--split", default="train", help="Dataset split when loading from HF Hub.")
    p_parse.add_argument("--column", default="raw_citation", help="Citation text column name.")
    p_parse.add_argument("--id-column", default="id", help="Record ID column name.")
    p_parse.add_argument("--presplit-merged", action="store_true", help="Conservatively split concatenated refs.")
    p_parse.add_argument("--no-guided-retry", action="store_true", help="Disable Pass-2 guided JSON retry.")
    p_parse.add_argument("--batch-size", type=int, default=None, help="Citations processed per inference batch.")
    p_parse.add_argument("--shard-size", type=int, default=None, help="Records per output shard.")
    p_parse.add_argument("--parquet", action="store_true", default=None, help="Also write Parquet shard mirrors.")
    p_parse.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint.json in output dir.")
    p_parse.add_argument("--json", action="store_true", dest="as_json", help="Print full JSON results to stdout.")

    # 3. pipeline
    p_pipe = sub.add_parser(
        "pipeline",
        help="Run coupled Stage 0 (PyMuPDF) -> Stage 1 (segment) -> Stage 2 (parse) pipeline.",
    )
    p_pipe.add_argument("source", help="PDF file, directory of PDFs, JSONL blocks file, or HF dataset URI.")
    p_pipe.add_argument("--output", help="Output directory for shards or .jsonl/.json file path.")
    p_pipe.add_argument("--hf-repo", default=None, help="Optional HF dataset repo ID for uploading shards.")
    p_pipe.add_argument("--private", action="store_true", default=True, help="Upload shards to a private HF repo.")
    p_pipe.add_argument("--public", action="store_false", dest="private", help="Upload shards to a public HF repo.")
    p_pipe.add_argument("--config", default="default_pipeline", help="Bundled config name or YAML file path.")
    p_pipe.add_argument("--backend", choices=("offline", "server"), default=None, help="Inference backend.")
    p_pipe.add_argument("--seg-base-url", default=None, help="Stage 1 vLLM server base URL.")
    p_pipe.add_argument("--parse-base-url", default=None, help="Stage 2 vLLM server base URL.")
    p_pipe.add_argument("--precision", choices=("auto", "fp8", "bf16"), default=None, help="Precision mode.")
    p_pipe.add_argument("--seg-model", default=None, help="Override Stage 1 model ID or local path.")
    p_pipe.add_argument("--parse-model", default=None, help="Override Stage 2 model ID or local path.")
    p_pipe.add_argument("--pdf-chunk-size", type=int, default=None, help="PDFs processed per chunk.")
    p_pipe.add_argument(
        "--super-chunk-docs",
        type=int,
        default=None,
        help="PDFs grouped per single-GPU two-phase super-chunk.",
    )
    p_pipe.add_argument("--batch-size", type=int, default=None, help="Citations processed per inference batch.")
    p_pipe.add_argument("--shard-size", type=int, default=None, help="Records flushed per output shard.")
    p_pipe.add_argument("--parquet", action="store_true", default=None, help="Also write Parquet shard mirrors.")
    p_pipe.add_argument(
        "--dual-resident",
        action="store_true",
        help="Keep Stage 1 and Stage 2 engines co-resident on a single >=48GB GPU.",
    )
    p_pipe.add_argument("--presplit-merged", action="store_true", help="Conservatively split concatenated refs.")
    p_pipe.add_argument("--no-guided-retry", action="store_true", help="Disable Pass-2 guided JSON retry.")
    p_pipe.add_argument("--window-max-tokens", type=int, default=None, help="Sliding-window token ceiling.")
    p_pipe.add_argument("--overlap-blocks", type=int, default=None, help="Sliding-window block overlap.")
    p_pipe.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint.json in output dir.")
    p_pipe.add_argument("--json", action="store_true", dest="as_json", help="Print full JSON results to stdout.")

    # 4. eval
    p_eval = sub.add_parser(
        "eval",
        help="Verify benchmark scores, score prediction JSONL files, or run live GPU evaluation.",
    )
    p_eval.add_argument(
        "--task",
        choices=("citation", "segmentation", "verify-dataset", "all"),
        default="verify-dataset",
        help="Evaluation task mode.",
    )
    p_eval.add_argument("--dataset-dir", default=None, help="Local directory for multilingual-ojs-citation-parsing-eval.")
    p_eval.add_argument(
        "--splits",
        default="ojs_test,pmc_test,ojs_uncertain",
        help="Comma-separated citation eval splits.",
    )
    p_eval.add_argument("--predictions", default=None, help="Pre-computed predictions JSONL file to score.")
    p_eval.add_argument("--gold", default=None, help="Gold JSONL file matching --predictions.")
    p_eval.add_argument("--config", default="default_pipeline", help="Bundled config name or YAML file path.")
    p_eval.add_argument("--backend", choices=("offline", "server"), default=None, help="Inference backend.")
    p_eval.add_argument("--base-url", default=None, help="Shared vLLM server base URL for live eval.")
    p_eval.add_argument("--seg-base-url", default=None, help="Stage 1 vLLM server base URL.")
    p_eval.add_argument("--parse-base-url", default=None, help="Stage 2 vLLM server base URL.")
    p_eval.add_argument("--precision", choices=("auto", "fp8", "bf16"), default=None, help="Precision mode.")
    p_eval.add_argument("--num-seg-docs", type=int, default=120, help="Synthetic docs for segmentation eval.")
    p_eval.add_argument("--output", default=None, help="Optional JSON report output file path.")
    p_eval.add_argument("--json", action="store_true", dest="as_json", help="Print JSON report to stdout.")

    return parser


def _emit_json(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _is_file_output_target(output: str | None) -> Path | None:
    if not output:
        return None
    path = Path(output)
    if path.is_dir():
        return None
    if path.suffix.lower() in (".jsonl", ".json"):
        return path
    return None


def _write_output_file_atomic(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    try:
        if path.suffix.lower() == ".jsonl":
            with tmp_path.open("w", encoding="utf-8") as fh:
                for rec in records:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        else:
            tmp_path.write_text(
                json.dumps(list(records), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "segment":
            cfg = load_config(args.config)
            out_file = _is_file_output_target(args.output)
            need_results = bool(args.as_json) or out_file is not None or args.output is None
            stats: dict[str, int] = {}
            results = segment_references(
                args.source,
                config=cfg,
                output_dir=None if out_file is not None else args.output,
                backend=args.backend,
                base_url=args.base_url,
                precision=args.precision,
                model_id=args.model,
                window_max_tokens=args.window_max_tokens,
                overlap_blocks=args.overlap_blocks,
                back_fraction=args.back_fraction,
                selective_guided_retry=False if args.no_guided_retry else None,
                shard_size=args.shard_size,
                resume=False if args.no_resume else None,
                write_parquet=True if args.parquet else None,
                return_results=need_results,
                stats_out=stats,
            )
            if out_file is not None:
                _write_output_file_atomic(out_file, [r.to_dict() for r in results])
            if args.as_json:
                _emit_json([r.to_dict() for r in results])
            else:
                num_docs = stats["num_docs"] if "num_docs" in stats else len(results)
                total_refs = (
                    stats["total_references"]
                    if "total_references" in stats
                    else sum(len(r.references) for r in results)
                )
                print(f"Segmented {num_docs} document(s); extracted {total_refs} reference(s).")
            return 0

        if args.command == "parse":
            cfg = load_config(args.config)
            out_file = _is_file_output_target(args.output)
            need_results = bool(args.as_json) or out_file is not None or args.output is None
            stats = {}
            results = parse_citations(
                args.source,
                config=cfg,
                output_dir=None if out_file is not None else args.output,
                backend=args.backend,
                base_url=args.base_url,
                precision=args.precision,
                model_id=args.model,
                presplit_merged=True if args.presplit_merged else None,
                selective_guided_retry=False if args.no_guided_retry else None,
                split=args.split,
                column=args.column,
                id_column=args.id_column,
                shard_size=args.shard_size,
                batch_size=args.batch_size,
                resume=False if args.no_resume else None,
                write_parquet=True if args.parquet else None,
                return_results=need_results,
                stats_out=stats,
            )
            if out_file is not None:
                _write_output_file_atomic(out_file, [r.to_dict() for r in results])
            if args.as_json:
                _emit_json([r.to_dict() for r in results])
            else:
                num_cits = stats["num_citations"] if "num_citations" in stats else len(results)
                valid = (
                    stats["schema_valid"]
                    if "schema_valid" in stats
                    else sum(1 for r in results if r.schema_valid)
                )
                print(f"Parsed {num_cits} citation(s) ({valid} schema-valid).")
            return 0

        if args.command == "pipeline":
            cfg = load_config(args.config)
            out_file = _is_file_output_target(args.output)
            if args.hf_repo and out_file is not None:
                raise ValueError("--hf-repo requires a directory --output path, not a single .jsonl/.json file")
            need_results = bool(args.as_json) or out_file is not None or args.output is None
            stats = {}
            results = run_pipeline(
                args.source,
                config=cfg,
                output_dir=None if out_file is not None else args.output,
                hf_repo=args.hf_repo,
                private=args.private,
                backend=args.backend,
                seg_base_url=args.seg_base_url,
                parse_base_url=args.parse_base_url,
                precision=args.precision,
                seg_model_id=args.seg_model,
                citation_model_id=args.parse_model,
                pdf_chunk_size=args.pdf_chunk_size,
                super_chunk_docs=args.super_chunk_docs,
                shard_size=args.shard_size,
                batch_size=args.batch_size,
                dual_resident=True if args.dual_resident else None,
                presplit_merged=True if args.presplit_merged else None,
                selective_guided_retry=False if args.no_guided_retry else None,
                window_max_tokens=args.window_max_tokens,
                overlap_blocks=args.overlap_blocks,
                resume=False if args.no_resume else None,
                write_parquet=True if args.parquet else None,
                return_results=need_results,
                stats_out=stats,
            )
            if out_file is not None:
                _write_output_file_atomic(out_file, [r.to_dict() for r in results])
            if args.as_json:
                _emit_json([r.to_dict() for r in results])
            else:
                num_docs = stats["num_docs"] if "num_docs" in stats else len(results)
                total_cits = (
                    stats["total_citations"]
                    if "total_citations" in stats
                    else sum(len(r.citations) for r in results)
                )
                print(f"Processed {num_docs} document(s); parsed {total_cits} citation(s).")
            return 0

        if args.command == "eval":
            cfg = load_config(args.config)
            splits = [s.strip() for s in args.splits.split(",") if s.strip()]
            report = run_evaluation(
                task=args.task,
                dataset_dir=args.dataset_dir,
                splits=splits,
                predictions_path=args.predictions,
                gold_path=args.gold,
                config=cfg,
                backend=args.backend,
                base_url=args.base_url,
                seg_base_url=args.seg_base_url,
                parse_base_url=args.parse_base_url,
                precision=args.precision,
                num_seg_docs=args.num_seg_docs,
                output_path=args.output,
            )
            if args.as_json:
                _emit_json(report)
            else:
                print(report["markdown"], end="")
            return 0
    except (FileNotFoundError, IsADirectoryError, ValueError) as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 1

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
