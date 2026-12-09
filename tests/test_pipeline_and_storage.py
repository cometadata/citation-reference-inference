"""Tests for Stage 1, Stage 2, coupled pipeline orchestration, and shard checkpoint resume."""

from __future__ import annotations

import importlib
import json
import logging
from pathlib import Path
import signal
import sys
import tempfile
from typing import Any, Sequence
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from citation_reference_inference.gpu import GPUInfo
from citation_reference_inference.hf_jobs import hf_job_runner
from citation_reference_inference.offline import GenerationOutput
from citation_reference_inference.pdf_blocks import VisualBlock
from citation_reference_inference.pipeline import (
    ParsedCitationResult,
    SegmentationResult,
    _assemble_doc_results,
    _build_citation_inputs_from_seg,
    parse_citations,
    run_pipeline,
    segment_references,
)
from citation_reference_inference.storage import (
    DocumentInput,
    ShardCheckpointManager,
    load_citation_inputs,
    load_pdf_inputs,
    normalize_records_for_parquet,
)


class _MockSegEngine:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def generate_with_retry(self, prompts: Sequence[str], **kwargs: Any) -> list[GenerationOutput]:
        self.calls.append(list(prompts))
        outs: list[GenerationOutput] = []
        for p in prompts:
            if "No references cited" in p:
                txt = json.dumps({"start": None, "end": None, "ref_starts": []})
            else:
                txt = json.dumps({"start": 2, "end": 4, "ref_starts": [2, 4]})
            outs.append(GenerationOutput(text=txt, prompt_tokens=100, output_tokens=16))
        return outs


class _MockParseEngine:
    def __init__(self) -> None:
        self.seen_prompts: list[str] = []

    def generate_with_retry(self, prompts: Sequence[str], **kwargs: Any) -> list[GenerationOutput]:
        self.seen_prompts.extend(prompts)
        outs: list[GenerationOutput] = []
        for p in prompts:
            # Extract user citation snippet from the Qwen3 prompt template for verification.
            user_seg = p.split("<|im_start|>user\n", 1)[-1].split("<|im_end|>", 1)[0]
            obj = {
                "authors": [{"surname": "Author", "given_names": "A."}],
                "collab": None,
                "article_title": user_seg[:40],
                "source": "Mock Journal",
                "year": "2023",
                "volume": "5",
                "issue": None,
                "fpage": "1",
                "lpage": "12",
                "doi": None,
                "pmid": None,
                "publication_type": "journal",
            }
            outs.append(GenerationOutput(text=json.dumps(obj), prompt_tokens=80, output_tokens=45))
        return outs


def _sample_docs() -> list[DocumentInput]:
    doc_a = DocumentInput(
        doc_id="paper_a",
        blocks=[
            VisualBlock(0, 0, (0.0, 0.0, 500.0, 20.0), "Discussion of empirical findings."),
            VisualBlock(1, 0, (0.0, 20.0, 500.0, 40.0), "References"),
            VisualBlock(2, 0, (0.0, 40.0, 500.0, 60.0), "[1] Alpha, A. (2020). Wrapped study"),
            VisualBlock(3, 0, (0.0, 60.0, 500.0, 80.0), "title continued. Journal One, 12, 1-10."),
            VisualBlock(4, 0, (0.0, 80.0, 500.0, 100.0), "[2] Beta, B. (2021). Second study. Journal Two, 8, 22-30."),
            VisualBlock(5, 0, (0.0, 100.0, 500.0, 120.0), "Funding: Grant 42."),
        ],
    )
    doc_b = DocumentInput(
        doc_id="paper_b",
        blocks=[
            VisualBlock(0, 0, (0.0, 0.0, 500.0, 20.0), "Editorial announcement."),
            VisualBlock(1, 0, (0.0, 20.0, 500.0, 40.0), "No references cited in this notice."),
        ],
    )
    return [doc_a, doc_b]


class TestPipelineAndStorage(unittest.TestCase):
    def test_standalone_segment_references(self) -> None:
        seg_eng = _MockSegEngine()
        with tempfile.TemporaryDirectory() as tmpdir:
            results = segment_references(_sample_docs(), output_dir=tmpdir, engine=seg_eng)
            self.assertEqual(len(results), 2)
            self.assertEqual(results[0].doc_id, "paper_a")
            self.assertEqual(results[0].ref_starts, [2, 4])
            self.assertEqual(len(results[0].references), 2)
            self.assertIn("Wrapped study title continued", results[0].references[0]["raw_citation"])

            self.assertEqual(results[1].doc_id, "paper_b")
            self.assertIsNone(results[1].start)
            self.assertEqual(results[1].references, [])

            ckpt = ShardCheckpointManager(tmpdir, resume=True, id_field="doc_id")
            self.assertEqual(ckpt.completed_ids, frozenset({"paper_a", "paper_b"}))

    def test_standalone_parse_citations_with_presplit_and_txt_loader(self) -> None:
        parse_eng = _MockParseEngine()
        with tempfile.TemporaryDirectory() as tmpdir:
            txt_path = Path(tmpdir) / "cits.txt"
            txt_path.write_text(
                "Single citation Smith, J. (2020). Clean study. J. Data, 4, 1-10.\n"
                "[1] First, A. (2020). Merged entry one. https://doi.org/10.1000/a "
                "[2] Second, B. (2021). Merged entry two. https://doi.org/10.1000/b\n",
                encoding="utf-8",
            )
            results = parse_citations(txt_path, presplit_merged=True, engine=parse_eng)
            self.assertEqual(len(results), 3)
            self.assertIsNone(results[0].split_subindex)
            self.assertEqual(results[1].split_subindex, 0)
            self.assertEqual(results[2].split_subindex, 1)
            self.assertTrue(all(r.schema_valid for r in results))

    def test_coupled_two_stage_pipeline_and_checkpoint_resume(self) -> None:
        seg_eng = _MockSegEngine()
        parse_eng = _MockParseEngine()
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "pipe_out"
            docs = _sample_docs()
            first_run = run_pipeline(
                docs,
                output_dir=out_dir,
                shard_size=1,
                seg_engine=seg_eng,
                parse_engine=parse_eng,
            )
            self.assertEqual(len(first_run), 2)
            self.assertEqual(len(first_run[0].citations), 2)
            self.assertEqual(first_run[0].citations[0].doc_id, "paper_a")
            self.assertEqual(first_run[0].citations[0].ref_index, 0)
            self.assertEqual(first_run[0].citations[1].ref_index, 1)
            self.assertEqual(len(first_run[1].citations), 0)

            # Re-run with the original 2 docs + 1 new doc: completed docs must be skipped!
            doc_c = DocumentInput(doc_id="paper_c", blocks=docs[0].blocks)
            prev_seg_calls = len(seg_eng.calls)
            prev_parse_seen = len(parse_eng.seen_prompts)
            second_run = run_pipeline(
                docs + [doc_c],
                output_dir=out_dir,
                shard_size=1,
                seg_engine=seg_eng,
                parse_engine=parse_eng,
                resume=True,
            )
            self.assertEqual(len(second_run), 1)
            self.assertEqual(second_run[0].doc_id, "paper_c")
            self.assertEqual(len(seg_eng.calls), prev_seg_calls + 1)
            self.assertEqual(len(seg_eng.calls[-1]), 1)
            self.assertEqual(len(parse_eng.seen_prompts), prev_parse_seen + 2)

            mgr = ShardCheckpointManager(out_dir, resume=True, id_field="doc_id")
            all_records = list(mgr.iter_all_records())
            self.assertEqual(len(all_records), 3)
            self.assertEqual([r["doc_id"] for r in all_records], ["paper_a", "paper_b", "paper_c"])

    def test_shard_checkpoint_manager_crash_recovery_without_checkpoint_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr1 = ShardCheckpointManager(tmpdir, shard_size=2, resume=True, id_field="citation_id")
            for i in range(5):
                mgr1.add_record(f"cit_{i}", {"citation_id": f"cit_{i}", "val": i})
            mgr1.flush()
            self.assertEqual(len(mgr1.shard_files), 3)

            # Simulate crash leaving shard files intact without checkpoint.json.
            mgr1.checkpoint_path.unlink()
            mgr2 = ShardCheckpointManager(tmpdir, shard_size=2, resume=True, id_field="citation_id")
            self.assertEqual(mgr2.completed_ids, frozenset(f"cit_{i}" for i in range(5)))
            # Duplicate additions are ignored; new item gets written to shard_00003.
            self.assertIsNone(mgr2.add_record("cit_0", {"citation_id": "cit_0", "val": 999}))
            mgr2.add_record("cit_5", {"citation_id": "cit_5", "val": 5})
            shard_new = mgr2.flush()
            self.assertIsNotNone(shard_new)
            self.assertEqual(shard_new.name, "shard_00003.jsonl")  # type: ignore[union-attr]
            self.assertEqual(len(list(mgr2.iter_all_records())), 6)

    def test_hf_job_runner_dispatch(self) -> None:
        parse_eng = _MockParseEngine()
        with tempfile.TemporaryDirectory() as tmpdir:
            in_jsonl = Path(tmpdir) / "in.jsonl"
            in_jsonl.write_text(
                json.dumps({"id": "c1", "raw_citation": "Smith (2022). Sample article."}) + "\n",
                encoding="utf-8",
            )
            out_dir = Path(tmpdir) / "job_out"
            summary = hf_job_runner.run_from_env(
                {
                    "TASK": "parse",
                    "INPUT_SOURCE": str(in_jsonl),
                    "OUTPUT_DIR": str(out_dir),
                    "SHARD_SIZE": "10",
                },
                install_signals=False,
                parse_engine=parse_eng,
            )
            self.assertEqual(summary["task"], "parse")
            self.assertEqual(summary["num_citations"], 1)
            self.assertEqual(summary["schema_valid"], 1)
            self.assertGreater(summary["rss_mb"], 0.0)

    def test_duplicate_doc_id_stems_and_integer_zero_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sub1 = Path(tmpdir) / "sub1"
            sub2 = Path(tmpdir) / "sub2"
            sub1.mkdir()
            sub2.mkdir()
            p1 = sub1 / "paper.pdf"
            p2 = sub2 / "paper.pdf"
            p1.write_bytes(b"%PDF-1.4\n")
            p2.write_bytes(b"%PDF-1.4\n")

            loaded = load_pdf_inputs([p1, p2])
            self.assertEqual([d.doc_id for d in loaded], ["sub1/paper", "sub2/paper"])

            # Duplicate DocumentInput doc_ids are disambiguated and persisted without cross-contamination.
            doc_blocks_1 = _sample_docs()[0].blocks
            assert doc_blocks_1 is not None
            doc_blocks_2 = [
                VisualBlock(0, 0, (0.0, 0.0, 500.0, 20.0), "Body."),
                VisualBlock(1, 0, (0.0, 20.0, 500.0, 40.0), "References"),
                VisualBlock(2, 0, (0.0, 40.0, 500.0, 60.0), "[1] Gamma, G. (2022). Third study."),
                VisualBlock(3, 0, (0.0, 60.0, 500.0, 80.0), "continued."),
                VisualBlock(4, 0, (0.0, 80.0, 500.0, 100.0), "[2] Delta, D. (2023). Fourth study."),
            ]
            dup_docs = [
                DocumentInput(doc_id="paper", pdf_path=p1, blocks=doc_blocks_1),
                DocumentInput(doc_id="paper", pdf_path=p2, blocks=doc_blocks_2),
            ]
            out_dir = Path(tmpdir) / "dup_out"
            results = run_pipeline(
                dup_docs,
                output_dir=out_dir,
                seg_engine=_MockSegEngine(),
                parse_engine=_MockParseEngine(),
            )
            self.assertEqual(len(results), 2)
            self.assertEqual([r.doc_id for r in results], ["sub1/paper", "sub2/paper"])
            self.assertEqual(len(results[0].citations), 2)
            self.assertEqual(len(results[1].citations), 2)
            self.assertIn("Alpha", results[0].citations[0].raw_citation)
            self.assertIn("Gamma", results[1].citations[0].raw_citation)

            persisted = list(ShardCheckpointManager(out_dir, resume=True, id_field="doc_id").iter_all_records())
            self.assertEqual(len(persisted), 2)
            self.assertEqual([r["doc_id"] for r in persisted], ["sub1/paper", "sub2/paper"])

        # Direct _assemble_doc_results also isolates duplicate doc_ids by ordinal.
        seg_a = SegmentationResult(
            "same", None, 2, 1, 0, 0, [0],
            [{"ref_index": 0, "block_start": 0, "block_end": 0, "raw_citation": "First ref"}], True,
        )
        seg_b = SegmentationResult(
            "same", None, 2, 1, 0, 0, [0],
            [{"ref_index": 0, "block_start": 0, "block_end": 0, "raw_citation": "Second ref"}], True,
        )
        c_inputs = _build_citation_inputs_from_seg([seg_a, seg_b])
        parsed_cits = [
            ParsedCitationResult(
                ci.citation_id, ci.raw_citation, None, "", False, False,
                doc_id=str(ci.metadata["doc_id"]), ref_index=0, metadata=dict(ci.metadata),
            )
            for ci in c_inputs
        ]
        assembled = _assemble_doc_results([seg_a, seg_b], parsed_cits)
        self.assertEqual([c.raw_citation for c in assembled[0].citations], ["First ref"])
        self.assertEqual([c.raw_citation for c in assembled[1].citations], ["Second ref"])

        # Integer id=0 must become "0", not fall through boolean `or` chains.
        zero_inputs = load_citation_inputs([{"id": 0, "raw_citation": "Smith (2020)."}])
        self.assertEqual(zero_inputs[0].citation_id, "0")

    def test_load_citation_inputs_urls_dois_and_missing_files(self) -> None:
        url_cit = "World Health Organization (2021). Global report. https://www.who.int/report.pdf"
        res_url = load_citation_inputs(url_cit)
        self.assertEqual(len(res_url), 1)
        self.assertEqual(res_url[0].raw_citation, url_cit)

        doi_cit = "10.1234/5678"
        res_doi = load_citation_inputs(doi_cit)
        self.assertEqual(len(res_doi), 1)
        self.assertEqual(res_doi[0].raw_citation, doi_cit)

        with self.assertRaises(FileNotFoundError):
            load_citation_inputs("nonexistent_file.jsonl")
        with self.assertRaises(FileNotFoundError):
            load_citation_inputs(Path("missing.txt"))
        with self.assertRaises(ValueError):
            load_citation_inputs("paper.pdf")

    def test_resume_false_cleans_ghost_shards_streaming_and_weighted_flush(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr_old = ShardCheckpointManager(tmpdir, shard_size=1, resume=True, id_field="citation_id")
            for i in range(3):
                mgr_old.add_record(f"old_{i}", {"citation_id": f"old_{i}"})
            mgr_old.flush()
            self.assertEqual(len(mgr_old.shard_files), 3)
            self.assertTrue((Path(tmpdir) / "shard_00001.jsonl").is_file())
            self.assertTrue((Path(tmpdir) / "shard_00002.jsonl").is_file())

            # Re-initializing with resume=False must wipe old ghost shards.
            mgr_fresh = ShardCheckpointManager(tmpdir, shard_size=10, resume=False, id_field="citation_id")
            mgr_fresh.add_record("new_0", {"citation_id": "new_0"})
            mgr_fresh.flush()
            self.assertFalse((Path(tmpdir) / "shard_00001.jsonl").exists())
            self.assertFalse((Path(tmpdir) / "shard_00002.jsonl").exists())

            mgr_reloaded = ShardCheckpointManager(tmpdir, shard_size=10, resume=True, id_field="citation_id")
            self.assertEqual(mgr_reloaded.total_records, 1)
            self.assertEqual(mgr_reloaded.completed_ids, frozenset({"new_0"}))

        # return_results=False streams shards without retaining ParsedCitationResult objects in RAM.
        with tempfile.TemporaryDirectory() as tmpdir:
            stats: dict[str, int] = {}
            out = parse_citations(
                ["Smith (2020). Study one.", "Jones (2021). Study two."],
                output_dir=tmpdir,
                batch_size=1,
                shard_size=10,
                return_results=False,
                stats_out=stats,
                engine=_MockParseEngine(),
            )
            self.assertEqual(out, [])
            self.assertEqual(stats["num_citations"], 2)
            self.assertEqual(stats["schema_valid"], 2)
            mgr_check = ShardCheckpointManager(tmpdir, resume=True, id_field="citation_id")
            self.assertEqual(mgr_check.total_records, 2)

        # Citation-weighted shard flushing in run_pipeline flushes when citation weight >= shard_size.
        with tempfile.TemporaryDirectory() as tmpdir:
            blocks = _sample_docs()[0].blocks
            assert blocks is not None
            docs_two = [
                DocumentInput(doc_id="d1", blocks=blocks),
                DocumentInput(doc_id="d2", blocks=blocks),
            ]
            ckpt = ShardCheckpointManager(tmpdir, shard_size=3, resume=False, id_field="doc_id")
            flushed_during_add: list[Path] = []
            orig_flush = ckpt.flush

            def _tracking_flush() -> Path | None:
                res = orig_flush()
                if res is not None:
                    flushed_during_add.append(res)
                return res

            ckpt.flush = _tracking_flush  # type: ignore[method-assign]
            run_pipeline(
                docs_two,
                shard_size=3,
                seg_engine=_MockSegEngine(),
                parse_engine=_MockParseEngine(),
                checkpoint_manager=ckpt,
            )
            # 2 docs x 2 citations = weight 4 >= shard_size 3 -> flushed on doc 2 (1 shard total).
            self.assertEqual(len(flushed_during_add), 1)
            self.assertEqual(ckpt.total_records, 2)

    def test_server_auto_launch_gpu_split_and_single_gpu_modes(self) -> None:
        h200_1 = [GPUInfo(0, "NVIDIA H200", 141_000, (9, 0))]
        h200_4 = [GPUInfo(i, "NVIDIA H200", 141_000, (9, 0)) for i in range(4)]

        class _FakeProc:
            def __init__(self, port: int) -> None:
                self.port = port
                self.pid = 90000 + port
                self._dead = False

            def poll(self) -> int | None:
                return 0 if self._dead else None

        class _FakeHTTPClient:
            def __init__(self, base_url: str, model_id: str, **kwargs: Any) -> None:
                self.base_url = base_url
                self.model_id = model_id

            def generate_batch_with_retry(
                self,
                items: Sequence[tuple[str, str]],
                *,
                task: str,
                **kwargs: Any,
            ) -> list[GenerationOutput]:
                outs: list[GenerationOutput] = []
                for _sys_p, user_p in items:
                    if task == "segmentation":
                        if "No references cited" in user_p:
                            txt = json.dumps({"start": None, "end": None, "ref_starts": []})
                        else:
                            txt = json.dumps({"start": 2, "end": 4, "ref_starts": [2, 4]})
                    else:
                        txt = json.dumps(
                            {
                                "authors": [{"surname": "Author", "given_names": "A."}],
                                "collab": None,
                                "article_title": user_p[:30],
                                "source": "Journal",
                                "year": "2023",
                                "volume": "1",
                                "issue": None,
                                "fpage": "1",
                                "lpage": "5",
                                "doi": None,
                                "pmid": None,
                                "publication_type": "journal",
                            }
                        )
                    outs.append(GenerationOutput(text=txt, output_tokens=20))
                return outs

            def close(self) -> None:
                return

        # 1) 1-GPU dual_resident=True: both servers launch with gpu_memory_utilization=0.42.
        launches_dual: list[dict[str, Any]] = []

        def _mock_launch_dual(model_cfg: Any, **kwargs: Any) -> Any:
            launches_dual.append({"stage": model_cfg.stage, "cfg": model_cfg, **kwargs})
            return _FakeProc(kwargs["port"])

        with (
            patch("citation_reference_inference.pipeline.detect_gpus", return_value=h200_1),
            patch("citation_reference_inference.pipeline.get_physical_gpu_ids", return_value=[0]),
            patch("citation_reference_inference.pipeline.launch_vllm_server", side_effect=_mock_launch_dual),
            patch("citation_reference_inference.pipeline.wait_for_server"),
            patch("citation_reference_inference.pipeline.shutdown_server"),
            patch("citation_reference_inference.pipeline.OpenAIVLLMClient", _FakeHTTPClient),
        ):
            res_dual = run_pipeline(_sample_docs(), backend="server", dual_resident=True)
            self.assertEqual(len(res_dual), 2)
            self.assertEqual(len(launches_dual), 2)
            self.assertEqual(launches_dual[0]["cfg"].gpu_memory_utilization, 0.42)
            self.assertEqual(launches_dual[1]["cfg"].gpu_memory_utilization, 0.42)
            self.assertEqual(launches_dual[0]["gpus"], h200_1)

        # 2) 1-GPU dual_resident=False: Stage 1 server shuts down BEFORE Stage 2 server launches.
        timeline: list[str] = []

        def _mock_launch_ts(model_cfg: Any, **kwargs: Any) -> Any:
            timeline.append(f"launch:{kwargs['port']}")
            return _FakeProc(kwargs["port"])

        def _mock_shutdown_ts(proc: Any, **kwargs: Any) -> None:
            timeline.append(f"shutdown:{proc.port}")
            proc._dead = True

        with (
            patch("citation_reference_inference.pipeline.detect_gpus", return_value=h200_1),
            patch("citation_reference_inference.pipeline.get_physical_gpu_ids", return_value=[0]),
            patch("citation_reference_inference.pipeline.launch_vllm_server", side_effect=_mock_launch_ts),
            patch("citation_reference_inference.pipeline.wait_for_server"),
            patch("citation_reference_inference.pipeline.shutdown_server", side_effect=_mock_shutdown_ts),
            patch("citation_reference_inference.pipeline.OpenAIVLLMClient", _FakeHTTPClient),
        ):
            res_ts = run_pipeline(_sample_docs(), backend="server", dual_resident=False)
            self.assertEqual(len(res_ts), 2)
            self.assertEqual(timeline, ["launch:8100", "shutdown:8100", "launch:8101", "shutdown:8101"])

        # 3) 4-GPU server auto-launch: 1:3 GPU split across ports 8100 and 8101.
        launches_4gpu: list[dict[str, Any]] = []

        def _mock_launch_4(model_cfg: Any, **kwargs: Any) -> Any:
            launches_4gpu.append({"stage": model_cfg.stage, **kwargs})
            return _FakeProc(kwargs["port"])

        with (
            patch("citation_reference_inference.pipeline.detect_gpus", return_value=h200_4),
            patch("citation_reference_inference.pipeline.get_physical_gpu_ids", return_value=[0, 1, 2, 3]),
            patch("citation_reference_inference.pipeline.launch_vllm_server", side_effect=_mock_launch_4),
            patch("citation_reference_inference.pipeline.wait_for_server"),
            patch("citation_reference_inference.pipeline.shutdown_server"),
            patch("citation_reference_inference.pipeline.OpenAIVLLMClient", _FakeHTTPClient),
        ):
            res_4 = run_pipeline(_sample_docs(), backend="server")
            self.assertEqual(len(res_4), 2)
            self.assertEqual(len(launches_4gpu), 2)
            self.assertEqual(launches_4gpu[0]["port"], 8100)
            self.assertEqual(list(launches_4gpu[0]["gpu_ids"]), [0])
            self.assertEqual(launches_4gpu[1]["port"], 8101)
            self.assertEqual(list(launches_4gpu[1]["gpu_ids"]), [1, 2, 3])

    def test_hf_job_runner_logger_hygiene_and_sigterm_handling(self) -> None:
        # Reloading hf_job_runner must add zero handlers to the root logger.
        root_logger = logging.getLogger()
        before_handlers = list(root_logger.handlers)
        importlib.reload(hf_job_runner)
        self.assertEqual(list(root_logger.handlers), before_handlers)

        # 1) SIGTERM between batches flushes buffered records cleanly via finally unwinding.
        with tempfile.TemporaryDirectory() as tmpdir:
            in_jsonl = Path(tmpdir) / "two_cits.jsonl"
            in_jsonl.write_text(
                json.dumps({"id": "c1", "raw_citation": "Smith (2020). One."}) + "\n"
                + json.dumps({"id": "c2", "raw_citation": "Jones (2021). Two."}) + "\n",
                encoding="utf-8",
            )
            out_dir = Path(tmpdir) / "sig_out"
            base_mock = _MockParseEngine()
            call_count = 0

            class _SigTermOnSecondBatch:
                def generate_with_retry(self, prompts: Sequence[str], **kwargs: Any) -> list[GenerationOutput]:
                    nonlocal call_count
                    call_count += 1
                    if call_count == 2:
                        hf_job_runner._handle_termination(signal.SIGTERM, None)
                    return base_mock.generate_with_retry(prompts, **kwargs)

            with self.assertRaises(SystemExit) as ctx_between:
                hf_job_runner.run_from_env(
                    {
                        "TASK": "parse",
                        "INPUT_SOURCE": str(in_jsonl),
                        "OUTPUT_DIR": str(out_dir),
                        "BATCH_SIZE": "1",
                        "SHARD_SIZE": "10",
                    },
                    install_signals=False,
                    parse_engine=_SigTermOnSecondBatch(),
                )
            self.assertEqual(ctx_between.exception.code, 128 + signal.SIGTERM)
            ckpt_check = ShardCheckpointManager(out_dir, resume=True, id_field="citation_id")
            self.assertEqual(ckpt_check.total_records, 1)
            self.assertEqual(ckpt_check.completed_ids, frozenset({"c1"}))

        # 2) SIGTERM arriving mid-flush completes shard + checkpoint atomically once, then exits.
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = ShardCheckpointManager(tmpdir, shard_size=10, resume=False, id_field="citation_id")
            ckpt.add_record("k1", {"citation_id": "k1", "val": 1})
            ckpt.add_record("k2", {"citation_id": "k2", "val": 2})

            orig_write_ckpt = ckpt._write_checkpoint_atomic

            def _interrupt_mid_flush() -> None:
                self.assertTrue(ckpt.in_flush)
                hf_job_runner._handle_termination(signal.SIGTERM, None)
                orig_write_ckpt()

            ckpt._write_checkpoint_atomic = _interrupt_mid_flush  # type: ignore[method-assign]
            hf_job_runner._ACTIVE_CHECKPOINT = ckpt
            try:
                with self.assertRaises(SystemExit) as ctx_mid:
                    ckpt.flush()
                self.assertEqual(ctx_mid.exception.code, 128 + signal.SIGTERM)
            finally:
                hf_job_runner._ACTIVE_CHECKPOINT = None

            self.assertFalse(ckpt.in_flush)
            self.assertEqual(len(ckpt.shard_files), 1)
            reloaded = ShardCheckpointManager(tmpdir, resume=True, id_field="citation_id")
            self.assertEqual(reloaded.total_records, 2)
            self.assertEqual(reloaded.completed_ids, frozenset({"k1", "k2"}))

    def test_parquet_record_normalization_and_atomic_mirror(self) -> None:
        cit_rec = ParsedCitationResult(
            citation_id="c0",
            raw_citation="Smith (2020).",
            parsed={
                "authors": [{"surname": "Smith", "given_names": "J."}],
                "collab": None,
                "article_title": "Study",
                "source": "Journal",
                "year": "2020",
                "volume": None,
                "issue": None,
                "fpage": None,
                "lpage": None,
                "doi": None,
                "pmid": None,
                "publication_type": "journal",
            },
            raw_output="{}",
            valid_json=True,
            schema_valid=True,
            metadata={},
        ).to_dict()

        norm_records, kind = normalize_records_for_parquet([cit_rec])
        self.assertEqual(kind, "citation")
        self.assertEqual(norm_records[0]["metadata"], "{}")
        self.assertIsNone(norm_records[0]["parsed"]["collab"])
        self.assertIsNone(norm_records[0]["split_subindex"])

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = ShardCheckpointManager(tmpdir, shard_size=1, resume=False, write_parquet=True, id_field="citation_id")
            try:
                import pyarrow.parquet as pq  # type: ignore

                ckpt.add_record("c0", cit_rec)
                pq_path = Path(tmpdir) / "shard_00000.parquet"
                self.assertTrue(pq_path.is_file())
                self.assertFalse((Path(tmpdir) / "shard_00000.parquet.tmp").exists())
                table = pq.read_table(str(pq_path))
                self.assertEqual(table.num_rows, 1)
                self.assertEqual(table.to_pylist()[0]["metadata"], "{}")
            except ImportError:
                # Verify atomic .parquet.tmp write and typed schema path via lightweight mock pyarrow.
                written_paths: list[str] = []
                captured_schema: list[Any] = []

                class _FakeTable:
                    @staticmethod
                    def from_pylist(recs: Any, schema: Any = None) -> Any:
                        captured_schema.append(schema)
                        return {"rows": recs, "schema": schema}

                class _FakePA:
                    Table = _FakeTable

                    @staticmethod
                    def string() -> str:
                        return "string"

                    @staticmethod
                    def int64() -> str:
                        return "int64"

                    @staticmethod
                    def float64() -> str:
                        return "float64"

                    @staticmethod
                    def bool_() -> str:
                        return "bool"

                    @staticmethod
                    def list_(inner: Any) -> tuple[str, Any]:
                        return ("list", inner)

                    @staticmethod
                    def struct(fields_list: Any) -> tuple[str, Any]:
                        return ("struct", fields_list)

                    @staticmethod
                    def field(name: str, dtype: Any) -> tuple[str, Any]:
                        return (name, dtype)

                    @staticmethod
                    def schema(fields_list: Any) -> tuple[str, Any]:
                        return ("schema", fields_list)

                class _FakePQ:
                    @staticmethod
                    def write_table(_table: Any, path_str: str) -> None:
                        written_paths.append(path_str)
                        Path(path_str).write_bytes(b"PAR1")

                fake_pa = _FakePA()
                fake_pq = _FakePQ()
                fake_pa.parquet = fake_pq  # type: ignore[attr-defined]
                with patch.dict(sys.modules, {"pyarrow": fake_pa, "pyarrow.parquet": fake_pq}):
                    ckpt.add_record("c0", cit_rec)
                self.assertEqual(len(written_paths), 1)
                self.assertTrue(written_paths[0].endswith("shard_00000.parquet.tmp"))
                self.assertTrue((Path(tmpdir) / "shard_00000.parquet").is_file())
                self.assertFalse((Path(tmpdir) / "shard_00000.parquet.tmp").exists())
                self.assertIsNotNone(captured_schema[0])


if __name__ == "__main__":
    unittest.main()
