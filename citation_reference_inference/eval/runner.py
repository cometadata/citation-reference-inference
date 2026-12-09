"""Evaluation runner for stored benchmark verification, JSONL scoring, and live GPU eval."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
from typing import Any, Sequence

from ..config import PipelineConfig, load_config
from ..storage import CitationInput, DocumentInput, _first_id, _first_optional_id
from .citation_scorer import evaluate_predictions, verify_dataset_scores
from .segmentation_scorer import build_synthetic_segmentation_eval, score_segmentation

DEFAULT_EVAL_DATASET_REPO = "cometadata/multilingual-ojs-citation-parsing-eval"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def resolve_eval_data_dir(data_dir: str | Path | None = None) -> Path:
    """Resolve the directory holding ojs_test.jsonl and pmc_test.jsonl, downloading if needed."""
    candidates: list[Path] = []
    if data_dir is not None:
        base = Path(data_dir)
        candidates.extend([base, base / "data"])

    pkg_root = Path(__file__).resolve().parent.parent.parent
    candidates.extend(
        [
            Path.cwd() / "data" / "multilingual-ojs-citation-parsing-eval" / "data",
            pkg_root / "data" / "multilingual-ojs-citation-parsing-eval" / "data",
            pkg_root.parent / "data" / "multilingual-ojs-citation-parsing-eval" / "data",
            Path("/eval_data/data"),
            Path("/eval_data"),
        ]
    )

    for cand in candidates:
        if (cand / "ojs_test.jsonl").is_file() and (cand / "pmc_test.jsonl").is_file():
            return cand

    try:
        from huggingface_hub import snapshot_download  # type: ignore

        downloaded = Path(
            snapshot_download(repo_id=DEFAULT_EVAL_DATASET_REPO, repo_type="dataset")
        )
        for cand in (downloaded / "data", downloaded):
            if (cand / "ojs_test.jsonl").is_file():
                return cand
    except Exception:
        pass

    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not find benchmark splits (ojs_test.jsonl, pmc_test.jsonl) in: {searched}"
    )


def verify_benchmark_dataset(data_dir: str | Path | None = None) -> dict[str, Any]:
    """Verify stored benchmark columns across all 6,691 ground-truth scores and aggregates."""
    resolved = resolve_eval_data_dir(data_dir)
    return verify_dataset_scores(resolved)


def score_predictions_file(
    predictions_path: str | Path,
    gold_path: str | Path,
    *,
    task: str = "citation",
    compute_pop_weighted: bool = True,
) -> dict[str, Any]:
    """Score a pre-computed predictions JSONL file against a gold JSONL file."""
    pred_rows = _load_jsonl(Path(predictions_path))
    gold_rows = _load_jsonl(Path(gold_path))

    if task == "citation":
        pred_by_id: dict[str, Any] = {}
        for row in pred_rows:
            rid = _first_optional_id(row.get("id"), row.get("citation_id"))
            if rid is not None:
                pred_by_id[rid] = row

        gold_ids = [_first_optional_id(g.get("id"), g.get("citation_id")) for g in gold_rows]
        aligned_preds: list[dict[str, Any] | str | None] = []
        if pred_by_id and all(gid is not None and gid in pred_by_id for gid in gold_ids):
            for gid in gold_ids:
                if gid is None:
                    raise ValueError("Missing gold citation ID during ID-aligned scoring")
                p_row = pred_by_id[gid]
                aligned_preds.append(
                    p_row["parsed"]
                    if "parsed" in p_row
                    else p_row.get("prediction", p_row.get("raw_output"))
                )
        else:
            if len(pred_rows) != len(gold_rows):
                raise ValueError(
                    f"Prediction count ({len(pred_rows)}) != gold count ({len(gold_rows)})"
                )
            for p_row in pred_rows:
                aligned_preds.append(
                    p_row["parsed"]
                    if "parsed" in p_row
                    else p_row.get("prediction", p_row.get("raw_output"))
                )

        return evaluate_predictions(
            gold_rows,
            aligned_preds,
            compute_pop_weighted=compute_pop_weighted,
        )

    if task == "segmentation":
        pred_by_doc: dict[str, Any] = {}
        for row in pred_rows:
            did = _first_optional_id(row.get("doc_id"), row.get("id"))
            if did is not None:
                pred_by_doc[did] = row

        golds: list[dict[str, Any]] = [g["gold"] if "gold" in g else g for g in gold_rows]
        gold_dids = [_first_optional_id(g.get("doc_id"), g.get("id")) for g in gold_rows]
        use_id_map = bool(pred_by_doc) and all(
            did is not None and did in pred_by_doc for did in gold_dids
        )
        if not use_id_map and len(pred_rows) != len(gold_rows):
            raise ValueError(
                f"Prediction count ({len(pred_rows)}) != gold count ({len(gold_rows)})"
            )

        aligned_seg: list[dict[str, Any] | str | None] = []
        for idx, did in enumerate(gold_dids):
            p_row = pred_by_doc[did] if (use_id_map and did is not None) else pred_rows[idx]
            if "start" in p_row and "end" in p_row and "ref_starts" in p_row:
                aligned_seg.append(
                    {
                        "start": p_row["start"],
                        "end": p_row["end"],
                        "ref_starts": p_row["ref_starts"],
                    }
                )
            else:
                aligned_seg.append(p_row.get("prediction", p_row.get("raw_output")))
        return score_segmentation(aligned_seg, golds)

    raise ValueError(f"Unsupported task for score_predictions_file: {task!r}")


def format_eval_markdown(report: dict[str, Any]) -> str:
    """Format an evaluation report dictionary into a compact Markdown summary table."""
    lines: list[str] = ["## Evaluation summary", ""]

    if "verify_dataset" in report:
        v = report["verify_dataset"]
        lines.append(
            f"Verified {v['total_checked']} per-record scores with {v['mismatches']} mismatches."
        )
        lines.append("")
        lines.append("| Split | GROBID-CRF | PMC DR-GRPO (canon) | Multilingual Qwen3-4B (raw) |")
        lines.append("|---|---:|---:|---:|")
        ojs_s = v["ojs_stratified"]
        ojs_p = v["ojs_pop_weighted"]
        pmc = v["pmc_unseen_journals"]
        lines.append(
            f"| OJS Stratified (n={ojs_s['n']}) | {ojs_s['grobid_crf']:.4f} | "
            f"{ojs_s['pmc_dr_grpo_canon']:.4f} | {ojs_s['multilingual_raw']:.4f} |"
        )
        lines.append(
            f"| OJS 20.7M Pop-Weighted (n={ojs_p['n']}) | {ojs_p['grobid_crf']:.4f} | "
            f"{ojs_p['pmc_dr_grpo_canon']:.4f} | {ojs_p['multilingual_raw']:.4f} |"
        )
        lines.append(
            f"| PMC Unseen Journals (n={pmc['n']}) | {pmc['grobid_crf']:.4f} | "
            f"{pmc['pmc_dr_grpo_canon']:.4f} | {pmc['multilingual_raw']:.4f} |"
        )
        lines.append("")

    if "citation" in report:
        lines.append("| Citation split | Rows | Valid JSON | Schema valid | Mean raw | Pop-weighted | PubType acc |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for split_name, metrics in report["citation"].items():
            mean_raw = metrics.get("mean_score_raw")
            pop_w = metrics.get("ojs_pop_weighted_score")
            pt_acc = metrics.get("pub_type_accuracy")
            mean_str = f"{mean_raw:.4f}" if mean_raw is not None else "n/a"
            pop_str = f"{pop_w:.4f}" if pop_w is not None else "n/a"
            pt_str = f"{pt_acc:.4f}" if pt_acc is not None else "n/a"
            lines.append(
                f"| {split_name} | {metrics['num_rows']} | "
                f"{metrics['valid_json_rate']:.4f} | {metrics['schema_valid_rate']:.4f} | "
                f"{mean_str} | {pop_str} | {pt_str} |"
            )
        lines.append("")

    if "segmentation" in report:
        seg = report["segmentation"]
        lines.append("| Metric | Value |")
        lines.append("|---|---:|")
        lines.append(f"| Docs | {seg['num_docs']} |")
        lines.append(f"| Valid JSON rate | {seg['valid_json_rate']:.4f} |")
        lines.append(f"| Reference presence F1 | {seg['reference_presence_f1']:.4f} |")
        lines.append(f"| Mean span IoU | {seg['mean_span_iou']:.4f} |")
        lines.append(f"| Mean exact ref_starts F1 | {seg['mean_exact_ref_starts_f1']:.4f} |")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def run_evaluation(
    *,
    task: str = "verify-dataset",
    dataset_dir: str | Path | None = None,
    splits: Sequence[str] = ("ojs_test", "pmc_test", "ojs_uncertain"),
    predictions_path: str | Path | None = None,
    gold_path: str | Path | None = None,
    config: PipelineConfig | None = None,
    backend: str | None = None,
    base_url: str | None = None,
    seg_base_url: str | None = None,
    parse_base_url: str | None = None,
    precision: str | None = None,
    num_seg_docs: int = 120,
    output_path: str | Path | None = None,
    seg_engine: Any | None = None,
    parse_engine: Any | None = None,
) -> dict[str, Any]:
    """Run dataset verification, offline JSONL scoring, or live Stage 1 / Stage 2 GPU eval."""
    report: dict[str, Any] = {"task": task}

    if predictions_path is not None:
        if gold_path is None:
            raise ValueError("--gold is required when scoring a pre-computed --predictions file")
        score_task = "segmentation" if task == "segmentation" else "citation"
        report["task"] = score_task
        report["predictions_eval"] = score_predictions_file(
            predictions_path,
            gold_path,
            task=score_task,
        )
        if score_task == "citation":
            report["citation"] = {"predictions": report["predictions_eval"]}
        else:
            report["segmentation"] = report["predictions_eval"]
    else:
        if task not in ("verify-dataset", "citation", "segmentation", "all"):
            raise ValueError(
                f"task must be one of 'verify-dataset', 'citation', 'segmentation', 'all'; got {task!r}"
            )

        resolved_dir: Path | None = None
        if task in ("verify-dataset", "citation", "all"):
            resolved_dir = resolve_eval_data_dir(dataset_dir)

        if task in ("verify-dataset", "all"):
            if resolved_dir is None:
                raise RuntimeError("Evaluation dataset directory could not be resolved")
            report["verify_dataset"] = verify_dataset_scores(resolved_dir)

        cfg = config if config is not None else load_config("default_pipeline")
        overrides: dict[str, Any] = {}
        if backend is not None:
            overrides["backend"] = backend
        if precision is not None:
            overrides["precision"] = precision
        if overrides:
            cfg = cfg.with_overrides(**overrides)

        split_slices: list[tuple[str, list[dict[str, Any]], int, int]] = []
        split_rows: dict[str, list[dict[str, Any]]] = {}
        combined_inputs: list[CitationInput] = []

        if task in ("citation", "all"):
            if resolved_dir is None:
                raise RuntimeError("Evaluation dataset directory could not be resolved")
            split_files: list[tuple[str, Path]] = []
            for split_name in splits:
                split_file = resolved_dir / f"{split_name}.jsonl"
                if not split_file.is_file():
                    raise FileNotFoundError(f"Split file not found: {split_file}")
                split_files.append((split_name, split_file))

            for split_name, split_file in split_files:
                rows = _load_jsonl(split_file)
                split_rows[split_name] = rows
                lo = len(combined_inputs)
                for i, r in enumerate(rows):
                    combined_inputs.append(
                        CitationInput(
                            citation_id=_first_id(
                                r.get("id"),
                                r.get("citation_id"),
                                fallback=f"{split_name}_{i}",
                            ),
                            raw_citation=str(r["raw_citation"]),
                        )
                    )
                split_slices.append((split_name, rows, lo, len(combined_inputs)))

        eval_cancel = threading.Event()

        def _run_citation_eval(active_parse_engine: Any | None) -> dict[str, Any]:
            from ..pipeline import parse_citations

            if eval_cancel.is_set():
                return {}
            active_max_tokens = (
                cfg.citation.retry_max_tokens
                if cfg.mitigations.selective_guided_retry
                else cfg.citation.first_pass_max_tokens
            )
            parsed_all = (
                parse_citations(
                    combined_inputs,
                    config=cfg,
                    backend=cfg.execution.backend,
                    base_url=parse_base_url or base_url or cfg.execution.parse_base_url,
                    precision=cfg.citation.resolve_precision(),
                    presplit_merged=False,
                    engine=active_parse_engine,
                )
                if combined_inputs
                else []
            )
            citation_report: dict[str, Any] = {}
            for split_name, rows, lo, hi in split_slices:
                slice_results = parsed_all[lo:hi]
                preds = [res.parsed for res in slice_results]
                tok_counts = [res.output_tokens for res in slice_results]
                finish_reasons = [res.finish_reason for res in slice_results]
                citation_report[split_name] = evaluate_predictions(
                    rows,
                    preds,
                    output_token_counts=tok_counts if any(tok_counts) else None,
                    finish_reasons=finish_reasons,
                    max_tokens=active_max_tokens,
                    compute_pop_weighted=(split_name == "ojs_test"),
                )
            return citation_report

        def _run_segmentation_eval(active_seg_engine: Any | None) -> dict[str, Any]:
            from ..pipeline import segment_references

            if eval_cancel.is_set():
                return {}
            citations_by_script: dict[str, list[str]] | None = None
            ojs_rows = split_rows.get("ojs_test")
            if ojs_rows is None:
                try:
                    dir_for_synth = resolved_dir or resolve_eval_data_dir(dataset_dir)
                    ojs_rows = _load_jsonl(dir_for_synth / "ojs_test.jsonl")
                except FileNotFoundError:
                    ojs_rows = None
            if ojs_rows is not None:
                grouped: dict[str, list[str]] = defaultdict(list)
                for row in ojs_rows:
                    grouped[str(row.get("script") or "ascii_latin")].append(
                        str(row["raw_citation"])
                    )
                citations_by_script = dict(grouped)

            synth_docs = build_synthetic_segmentation_eval(
                citations_by_script,
                num_docs=num_seg_docs,
            )
            doc_inputs = [
                DocumentInput(doc_id=d["doc_id"], blocks=d["blocks"]) for d in synth_docs
            ]
            if eval_cancel.is_set():
                return {}
            seg_results = segment_references(
                doc_inputs,
                config=cfg,
                backend=cfg.execution.backend,
                base_url=seg_base_url or base_url or cfg.execution.seg_base_url,
                precision=cfg.segmentation.resolve_precision(),
                engine=active_seg_engine,
            )
            seg_preds = [
                {"start": res.start, "end": res.end, "ref_starts": res.ref_starts}
                if res.valid_json
                else None
                for res in seg_results
            ]
            return score_segmentation(seg_preds, [d["gold"] for d in synth_docs])

        ran_parallel = False
        if (
            task == "all"
            and parse_engine is None
            and seg_engine is None
            and cfg.execution.backend == "offline"
        ):
            from ..gpu import detect_gpus, get_physical_gpu_ids, recommend_pipeline_gpu_split
            from ..offline import DataParallelOfflineEngine

            gpus = detect_gpus()
            gpu_ids = get_physical_gpu_ids(gpus=gpus)
            if len(gpu_ids) >= 2:
                seg_idxs, _parse_idxs = recommend_pipeline_gpu_split(len(gpu_ids), gpus or None)
                seg_n = len(seg_idxs)
                seg_gpu_ids = gpu_ids[:seg_n]
                parse_gpu_ids = gpu_ids[seg_n:]
                seg_gpus = gpus[:seg_n] if gpus else []
                parse_gpus = gpus[seg_n:] if gpus else []

                seg_pool: DataParallelOfflineEngine | None = None
                parse_pool: DataParallelOfflineEngine | None = None
                eval_executor: ThreadPoolExecutor | None = None
                try:
                    seg_pool = DataParallelOfflineEngine(
                        cfg.segmentation,
                        gpu_ids=seg_gpu_ids,
                        gpus=seg_gpus,
                        force_spawn=True,
                        wait_until_ready=False,
                    )
                    if combined_inputs:
                        parse_pool = DataParallelOfflineEngine(
                            cfg.citation,
                            gpu_ids=parse_gpu_ids,
                            gpus=parse_gpus,
                            force_spawn=True,
                            wait_until_ready=False,
                        )
                    seg_pool.wait_ready()
                    if parse_pool is not None:
                        parse_pool.wait_ready()

                    eval_executor = ThreadPoolExecutor(
                        max_workers=2,
                        thread_name_prefix="eval-parallel",
                    )
                    cit_fut = eval_executor.submit(_run_citation_eval, parse_pool)
                    seg_fut = eval_executor.submit(_run_segmentation_eval, seg_pool)
                    report["citation"] = cit_fut.result()
                    report["segmentation"] = seg_fut.result()
                    ran_parallel = True
                finally:
                    eval_cancel.set()
                    if seg_pool is not None:
                        seg_pool.close()
                    if parse_pool is not None:
                        parse_pool.close()
                    if eval_executor is not None:
                        eval_executor.shutdown(wait=True, cancel_futures=True)

        if not ran_parallel:
            if task in ("citation", "all"):
                report["citation"] = _run_citation_eval(parse_engine)
            if task in ("segmentation", "all"):
                report["segmentation"] = _run_segmentation_eval(seg_engine)

    report["markdown"] = format_eval_markdown(report)
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
