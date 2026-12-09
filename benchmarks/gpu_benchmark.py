#!/usr/bin/env python3
"""Deterministic GPU throughput and evaluation parity benchmark harness for HF Jobs."""

from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

REPO_ROOT = Path(os.environ.get("BENCH_CODE_DIR") or Path(__file__).resolve().parent.parent).resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import pymupdf as fitz  # type: ignore
except ImportError:
    import fitz  # type: ignore

from citation_reference_inference.config import load_config
from citation_reference_inference.eval.runner import resolve_eval_data_dir, run_evaluation
from citation_reference_inference.eval.segmentation_scorer import build_synthetic_segmentation_eval
from citation_reference_inference.gpu import detect_gpus
from citation_reference_inference.offline import DataParallelOfflineEngine
from citation_reference_inference.pipeline import (
    parse_citations,
    run_pipeline,
    segment_references,
)
from citation_reference_inference.storage import CitationInput, DocumentInput


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _get_vllm_env_info() -> dict[str, Any]:
    info: dict[str, Any] = {"python": sys.version.split()[0], "cpu_count": os.cpu_count()}
    try:
        import torch  # type: ignore

        info["torch"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
    except Exception as exc:
        info["torch_error"] = str(exc)
    try:
        import vllm  # type: ignore

        info["vllm"] = vllm.__version__
    except Exception as exc:
        info["vllm_error"] = str(exc)
    gpus = detect_gpus()
    info["gpus"] = [
        {
            "index": g.index,
            "name": g.name,
            "vram_mb": g.vram_mb,
            "sm_arch": g.sm_arch,
            "supports_fp8": g.supports_fp8,
        }
        for g in gpus
    ]
    return info


def _build_citation_workloads(
    eval_dir: Path,
) -> tuple[list[CitationInput], list[CitationInput], dict[str, list[str]]]:
    all_rows: list[dict[str, Any]] = []
    by_script: dict[str, list[str]] = defaultdict(list)
    for split_name in ("ojs_train", "ojs_test", "pmc_test", "ojs_uncertain"):
        p = eval_dir / f"{split_name}.jsonl"
        if p.is_file():
            rows = _load_jsonl(p)
            all_rows.extend(rows)
            for r in rows:
                sc = str(r.get("script") or "ascii_latin")
                by_script[sc].append(str(r["raw_citation"]))

    # 1. Strictly unique citations (N = 2 * len(all_rows) = 6,548) so dedup cannot inflate raw model speed.
    seen_texts: set[str] = set()
    unique_inputs: list[CitationInput] = []
    for idx, row in enumerate(all_rows):
        base = str(row["raw_citation"]).strip()
        cand1 = base if base not in seen_texts else f"{base} [{idx}]"
        seen_texts.add(cand1)
        unique_inputs.append(CitationInput(citation_id=f"uniq_a_{idx:05d}", raw_citation=cand1))

    for idx, row in enumerate(all_rows):
        base = str(row["raw_citation"]).strip()
        # Slightly perturb page/item number so prefix cache & dedup cannot trivialize the second half.
        cand2 = f"[{idx + 101}] {base}"
        if cand2 in seen_texts:
            cand2 = f"[{idx + 101}a] {base}"
        seen_texts.add(cand2)
        unique_inputs.append(CitationInput(citation_id=f"uniq_b_{idx:05d}", raw_citation=cand2))

    # 2. Corpus mix (N = 8,192) with ~33% duplicate rate (20% popular landmark draws plus pool wrap across 8,192 rows).
    rng = random.Random(20261209)
    pool = [u.raw_citation for u in unique_inputs]
    popular_landmarks = pool[:256]
    realistic_inputs: list[CitationInput] = []
    for idx in range(8192):
        if rng.random() < 0.20:
            txt = rng.choice(popular_landmarks)
        else:
            txt = pool[idx % len(pool)]
        realistic_inputs.append(CitationInput(citation_id=f"corp_{idx:05d}", raw_citation=txt))

    return unique_inputs, realistic_inputs, dict(by_script)


def _build_segmentation_workload(
    citations_by_script: dict[str, list[str]],
    num_standard: int = 380,
    num_long: int = 20,
) -> list[DocumentInput]:
    std_docs = build_synthetic_segmentation_eval(
        citations_by_script,
        num_docs=num_standard,
        seed=101,
        num_zero_ref=30,
        doc_id_prefix="bench_seg_std",
    )
    doc_inputs: list[DocumentInput] = [
        DocumentInput(doc_id=d["doc_id"], blocks=d["blocks"]) for d in std_docs
    ]

    # Add 20 long monograph-scale multi-window documents (~18k-22k tokens each).
    base_long = build_synthetic_segmentation_eval(
        citations_by_script,
        num_docs=num_long,
        seed=202,
        num_zero_ref=0,
        doc_id_prefix="bench_seg_long",
    )
    from citation_reference_inference.pdf_blocks import VisualBlock

    for l_idx, d in enumerate(base_long):
        expanded_blocks: list[VisualBlock] = []
        repeat_factor = 7
        next_b = 0
        for _rep in range(repeat_factor):
            for blk in d["blocks"]:
                expanded_blocks.append(
                    VisualBlock(
                        index=next_b,
                        page=next_b // 18,
                        bbox=blk.bbox,
                        text=blk.text,
                    )
                )
                next_b += 1
        doc_inputs.append(DocumentInput(doc_id=f"bench_seg_long_{l_idx:03d}", blocks=expanded_blocks))

    return doc_inputs


def _generate_synthetic_pdfs(
    pdf_dir: Path,
    citations_by_script: dict[str, list[str]],
    num_pdfs: int = 240,
) -> list[Path]:
    """Create real multi-page PDF files on disk via PyMuPDF to benchmark full Stage 0->1->2."""
    pdf_dir.mkdir(parents=True, exist_ok=True)
    # Use ASCII + Extended Latin for default Helvetica font in fitz so text extraction is exact and clean.
    latin_citations = {
        "ascii_latin": citations_by_script.get("ascii_latin", []),
        "extended_latin": citations_by_script.get("extended_latin", []),
    }
    synth = build_synthetic_segmentation_eval(
        latin_citations,
        num_docs=num_pdfs,
        seed=303,
        num_zero_ref=12,
        doc_id_prefix="bench_pdf",
    )
    paths: list[Path] = []
    for d in synth:
        out_pdf = pdf_dir / f"{d['doc_id']}.pdf"
        if out_pdf.is_file():
            paths.append(out_pdf)
            continue
        pdf = fitz.open()
        # 3 front-matter pages (skipped by back_fraction=0.65 on ~9-page PDFs)
        for front_p in range(3):
            page = pdf.new_page(width=595, height=842)
            for blk_i in range(6):
                y0 = 60 + blk_i * 110
                rect = fitz.Rect(50, y0, 545, y0 + 90)
                page.insert_textbox(
                    rect,
                    f"Section {front_p + 1}.{blk_i + 1}: Empirical methods and dataset construction "
                    f"for longitudinal bibliometric cohort study ({d['doc_id']}).",
                    fontsize=10,
                )

        blocks = d["blocks"]
        per_page = 8
        for lo in range(0, len(blocks), per_page):
            page = pdf.new_page(width=595, height=842)
            for slot, blk in enumerate(blocks[lo : lo + per_page]):
                y0 = 45 + slot * 95
                rect = fitz.Rect(50, y0, 545, y0 + 85)
                safe_txt = blk.text.encode("latin-1", errors="replace").decode("latin-1")
                page.insert_textbox(rect, safe_txt, fontsize=9.5)

        pdf.save(str(out_pdf))
        pdf.close()
        paths.append(out_pdf)
    return paths


def run_benchmark() -> dict[str, Any]:
    config_name = os.environ.get("BENCH_CONFIG", "default_pipeline")
    precision = os.environ.get("BENCH_PRECISION", "auto")
    label = os.environ.get("BENCH_LABEL", "baseline")
    pdf_count = int(os.environ.get("BENCH_NUM_PDFS", "240"))
    pdf_chunk_size = int(os.environ.get("BENCH_PDF_CHUNK_SIZE", "120"))
    skip_default_cold_e2e = os.environ.get("BENCH_SKIP_COLD_E2E", "0") == "1"

    cfg = load_config(config_name).with_overrides(precision=precision)
    seg_dir = os.environ.get("BENCH_SEG_MODEL_DIR", "")
    cit_dir = os.environ.get("BENCH_CIT_MODEL_DIR", "")
    if seg_dir and Path(seg_dir).is_dir():
        cfg = cfg.with_overrides(seg_model_id=seg_dir)
    if cit_dir and Path(cit_dir).is_dir():
        cfg = cfg.with_overrides(citation_model_id=cit_dir)
    eval_dir = resolve_eval_data_dir(os.environ.get("EVAL_DATASET_DIR") or None)
    env_info = _get_vllm_env_info()

    unique_cits, realistic_cits, cits_by_script = _build_citation_workloads(eval_dir)
    seg_docs = _build_segmentation_workload(cits_by_script, num_standard=380, num_long=20)
    pdf_dir = Path("/tmp/bench_real_pdfs")
    t_pdf_gen0 = time.perf_counter()
    _generate_synthetic_pdfs(pdf_dir, cits_by_script, num_pdfs=pdf_count)
    pdf_gen_s = round(time.perf_counter() - t_pdf_gen0, 2)

    results: dict[str, Any] = {
        "label": label,
        "config_name": config_name,
        "precision": precision,
        "env": env_info,
        "config": cfg.to_dict(),
        "pdf_fixture_gen_s": pdf_gen_s,
    }

    # 1. Full live Eval (wall-clock + accuracy parity across ojs_test, pmc_test, ojs_uncertain, and 120-doc seg)
    t_eval0 = time.perf_counter()
    eval_report = run_evaluation(
        task="all",
        dataset_dir=eval_dir,
        splits=("ojs_test", "pmc_test", "ojs_uncertain"),
        config=cfg,
        num_seg_docs=120,
    )
    eval_wall_s = round(time.perf_counter() - t_eval0, 3)
    results["eval_wall_s"] = eval_wall_s
    results["eval_summary"] = {
        "verify_mismatches": eval_report["verify_dataset"]["mismatches"],
        "ojs_test": {
            k: eval_report["citation"]["ojs_test"].get(k)
            for k in (
                "num_rows",
                "valid_json_rate",
                "schema_valid_rate",
                "truncation_rate",
                "mean_score_raw",
                "ojs_pop_weighted_score",
                "pub_type_accuracy",
                "ref_bf16_parity",
            )
        },
        "pmc_test": {
            k: eval_report["citation"]["pmc_test"].get(k)
            for k in (
                "num_rows",
                "valid_json_rate",
                "schema_valid_rate",
                "truncation_rate",
                "mean_score_raw",
                "mean_score_canon",
                "pub_type_accuracy",
                "ref_bf16_parity",
            )
        },
        "ojs_uncertain": {
            k: eval_report["citation"]["ojs_uncertain"].get(k)
            for k in (
                "num_rows",
                "valid_json_rate",
                "schema_valid_rate",
                "truncation_rate",
                "mean_score_raw",
                "pub_type_accuracy",
            )
        },
        "segmentation": eval_report["segmentation"],
    }

    # 2. Stage 2 Warm Steady-State Throughput (Unique N=6,548 and Realistic Corpus N=8,192)
    t_s2_init0 = time.perf_counter()
    with DataParallelOfflineEngine(cfg.citation) as parse_eng:
        s2_init_s = round(time.perf_counter() - t_s2_init0, 3)
        # Warmup
        _ = parse_citations(unique_cits[:64], config=cfg, engine=parse_eng)

        t0 = time.perf_counter()
        uniq_res = parse_citations(unique_cits, config=cfg, engine=parse_eng)
        uniq_s = time.perf_counter() - t0
        uniq_out_toks = sum(r.output_tokens for r in uniq_res)
        uniq_retries = sum(1 for r in uniq_res if r.retried_guided)

        t1 = time.perf_counter()
        corp_res = parse_citations(realistic_cits, config=cfg, engine=parse_eng)
        corp_s = time.perf_counter() - t1
        corp_out_toks = sum(r.output_tokens for r in corp_res)
        corp_retries = sum(1 for r in corp_res if r.retried_guided)

        s2_meta = parse_eng.worker_metadata

    results["stage2_warm"] = {
        "engine_init_s": s2_init_s,
        "worker_metadata": s2_meta,
        "unique_6548": {
            "num_citations": len(uniq_res),
            "elapsed_s": round(uniq_s, 3),
            "citations_per_s": round(len(uniq_res) / uniq_s, 2),
            "output_tokens": uniq_out_toks,
            "output_tokens_per_s": round(uniq_out_toks / uniq_s, 2),
            "schema_valid_rate": round(sum(1 for r in uniq_res if r.schema_valid) / len(uniq_res), 6),
            "retry_count": uniq_retries,
            "retry_rate": round(uniq_retries / len(uniq_res), 6),
        },
        "realistic_8192": {
            "num_citations": len(corp_res),
            "elapsed_s": round(corp_s, 3),
            "citations_per_s": round(len(corp_res) / corp_s, 2),
            "output_tokens": corp_out_toks,
            "output_tokens_per_s": round(corp_out_toks / corp_s, 2),
            "schema_valid_rate": round(sum(1 for r in corp_res if r.schema_valid) / len(corp_res), 6),
            "retry_count": corp_retries,
            "retry_rate": round(corp_retries / len(corp_res), 6),
        },
    }

    # 3. Stage 1 Warm Steady-State Throughput (N=400 docs: 380 standard + 20 multi-window long monographs)
    t_s1_init0 = time.perf_counter()
    with DataParallelOfflineEngine(cfg.segmentation) as seg_eng:
        s1_init_s = round(time.perf_counter() - t_s1_init0, 3)
        # Warmup
        _ = segment_references(seg_docs[:16], config=cfg, engine=seg_eng)

        t0 = time.perf_counter()
        seg_res = segment_references(seg_docs, config=cfg, engine=seg_eng)
        seg_s = time.perf_counter() - t0
        total_wins = sum(r.num_windows for r in seg_res)
        total_refs = sum(len(r.references) for r in seg_res)
        seg_retries = sum(1 for r in seg_res if r.retried_guided)
        s1_meta = seg_eng.worker_metadata

    results["stage1_warm"] = {
        "engine_init_s": s1_init_s,
        "worker_metadata": s1_meta,
        "docs_400": {
            "num_docs": len(seg_res),
            "total_windows": total_wins,
            "total_references": total_refs,
            "elapsed_s": round(seg_s, 3),
            "pdfs_per_s": round(len(seg_res) / seg_s, 2),
            "windows_per_s": round(total_wins / seg_s, 2),
            "valid_json_rate": round(sum(1 for r in seg_res if r.valid_json) / len(seg_res), 6),
            "retry_count": seg_retries,
        },
    }

    # 4. Coupled End-to-End PDF Pipeline (240 real PDFs across 2 chunks of 120 PDFs)
    # 4a. Warm dual-resident engines (measures pure Stage 0 -> Stage 1 -> Stage 2 steady-state E2E)
    gpus = detect_gpus()
    min_vram = min((g.vram_mb for g in gpus), default=0)
    if min_vram >= 42_000:
        seg_dual_cfg = cfg.segmentation.with_overrides(
            gpu_memory_utilization=cfg.segmentation.gpu_memory_utilization or 0.42
        )
        cit_dual_cfg = cfg.citation.with_overrides(
            gpu_memory_utilization=cfg.citation.gpu_memory_utilization or 0.42
        )
        with (
            DataParallelOfflineEngine(seg_dual_cfg) as seg_e2e,
            DataParallelOfflineEngine(cit_dual_cfg) as cit_e2e,
        ):
            # Warmup 4 PDFs
            sample_pdfs = sorted(pdf_dir.glob("*.pdf"))[:4]
            _ = run_pipeline(
                sample_pdfs,
                config=cfg,
                pdf_chunk_size=pdf_chunk_size,
                seg_engine=seg_e2e,
                parse_engine=cit_e2e,
            )

            t_e2e_warm0 = time.perf_counter()
            e2e_warm_docs = run_pipeline(
                pdf_dir,
                config=cfg,
                pdf_chunk_size=pdf_chunk_size,
                seg_engine=seg_e2e,
                parse_engine=cit_e2e,
            )
            e2e_warm_s = time.perf_counter() - t_e2e_warm0
            e2e_warm_refs = sum(len(d.citations) for d in e2e_warm_docs)
            results["pipeline_e2e_warm_dual"] = {
                "num_pdfs": len(e2e_warm_docs),
                "total_citations": e2e_warm_refs,
                "elapsed_s": round(e2e_warm_s, 3),
                "pdfs_per_s": round(len(e2e_warm_docs) / e2e_warm_s, 2),
                "refs_per_s": round(e2e_warm_refs / e2e_warm_s, 2),
            }

    # 4b. Default out-of-the-box `run_pipeline(pdf_dir, pdf_chunk_size=120)` wall-clock (what a user experiences!)
    if not skip_default_cold_e2e:
        t_e2e_def0 = time.perf_counter()
        e2e_def_docs = run_pipeline(
            pdf_dir,
            config=cfg,
            pdf_chunk_size=pdf_chunk_size,
        )
        e2e_def_s = time.perf_counter() - t_e2e_def0
        e2e_def_refs = sum(len(d.citations) for d in e2e_def_docs)
        results["pipeline_e2e_default"] = {
            "num_pdfs": len(e2e_def_docs),
            "total_citations": e2e_def_refs,
            "elapsed_s": round(e2e_def_s, 3),
            "pdfs_per_s": round(len(e2e_def_docs) / e2e_def_s, 2),
            "refs_per_s": round(e2e_def_refs / e2e_def_s, 2),
        }

    return results


def main() -> int:
    payload = run_benchmark()
    out_path = os.environ.get("BENCH_OUTPUT_JSON")
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("===BENCHMARK_JSON_START===", flush=True)
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    print("===BENCHMARK_JSON_END===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
