"""Tests for JATS citation scoring, segmentation scoring, and 6,691 ground-truth score parity."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import threading
from typing import Any, Sequence
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from citation_reference_inference.eval.citation_scorer import (
    canonicalize_prediction,
    evaluate_predictions,
    normalize_given_names,
    normalize_scalar,
    normalize_text,
    score_citation,
)
from citation_reference_inference.eval.runner import (
    format_eval_markdown,
    run_evaluation,
    score_predictions_file,
    verify_benchmark_dataset,
)
from citation_reference_inference.eval.segmentation_scorer import (
    build_synthetic_segmentation_eval,
    is_valid_segmentation_prediction,
    score_segmentation,
)
from citation_reference_inference.gpu import GPUInfo
from citation_reference_inference.offline import GenerationOutput
from citation_reference_inference.pipeline import parse_citations as real_parse_citations

WORKSPACE_EVAL_DIR = (
    REPO_ROOT.parent / "data" / "multilingual-ojs-citation-parsing-eval" / "data"
)


class TestCitationAndSegmentationScorers(unittest.TestCase):
    def test_citation_scorer_edge_cases(self) -> None:
        self.assertEqual(score_citation(None, {"source": "X"}), 0.0)
        self.assertEqual(score_citation({}, {"source": "X"}), 0.0)

        # Greek final sigma Unicode casefold.
        self.assertEqual(normalize_text("\u0393\u03bd\u03ce\u03c3\u03b5\u03b9\u03c2"), "\u03b3\u03bd\u03ce\u03c3\u03b5\u03b9\u03c3")

        # ASCII-only initial collapse preserves non-ASCII Turkish initials.
        self.assertEqual(normalize_given_names("Y S"), "ys")
        self.assertEqual(normalize_given_names("\u015e N"), "\u015f n")

        # Ordered greedy author matching on Kim J vs Kim EJ.
        gold_kim = {
            "authors": [
                {"surname": "Kim", "given_names": "J"},
                {"surname": "Lee", "given_names": "SH"},
                {"surname": "Kim", "given_names": "EJ"},
            ],
            "source": "J",
        }
        pred_kim = {
            "authors": [
                {"surname": "Leesh", "given_names": "Kimj"},
                {"surname": "", "given_names": "Kimej"},
            ],
            "source": "J",
        }
        self.assertEqual(score_citation(pred_kim, gold_kim), 0.83)

        # Non-empty raw author list normalizing to empty strings still incurs penalty.
        self.assertEqual(
            score_citation(
                {"authors": [{"surname": "", "given_names": "*"}], "source": "S"},
                {"authors": [], "source": "S"},
            ),
            0.75,
        )

        # Standalone book canonicalization promotes article_title to source.
        gold_book = {"source": "The Ethnographic Self", "year": "1999", "publication_type": "book"}
        pred_book = {
            "article_title": "The Ethnographic Self",
            "source": "Sage",
            "year": "1999",
            "publication_type": "book",
        }
        self.assertEqual(score_citation(pred_book, gold_book, canon=False), 0.674)
        self.assertEqual(score_citation(pred_book, gold_book, canon=True), 1.0)
        canon_pred = canonicalize_prediction(pred_book)
        assert canon_pred is not None
        self.assertIsNone(canon_pred["article_title"])
        self.assertEqual(canon_pred["source"], "The Ethnographic Self")

        # Scalar DOI prefix and Unicode dash normalization.
        self.assertEqual(normalize_scalar("doi", "https://dx.doi.org/10.1000/ABC 1"), "10.1000/abc1")
        self.assertEqual(normalize_scalar("fpage", "10\u201312"), "10-12")
        self.assertEqual(normalize_scalar("volume", "(14)"), "14")

    def test_evaluate_predictions_strata_and_truncation(self) -> None:
        gold = {
            "authors": [{"surname": "Smith", "given_names": "J."}],
            "collab": None,
            "article_title": "Title",
            "source": "Journal",
            "year": "2020",
            "volume": "1",
            "issue": None,
            "fpage": "1",
            "lpage": "5",
            "doi": None,
            "pmid": None,
            "publication_type": "journal",
        }
        rows = [
            {
                "id": "r1",
                "script": "ascii_latin",
                "edge_case_tags": ["journal"],
                "gold_parsed": gold,
                "multilingual_qwen3_4b_parsed": gold,
            },
            {
                "id": "r2",
                "script": "cyrillic",
                "edge_case_tags": ["truncated_or_malformed"],
                "gold_parsed": gold,
                "multilingual_qwen3_4b_parsed": gold,
            },
        ]
        preds = [json.dumps(gold), '{"authors": [']
        metrics = evaluate_predictions(rows, preds, compute_pop_weighted=True)
        self.assertEqual(metrics["num_rows"], 2)
        self.assertEqual(metrics["valid_json_rate"], 0.5)
        self.assertEqual(metrics["schema_valid_rate"], 0.5)
        self.assertEqual(metrics["truncation_count"], 1)
        self.assertEqual(metrics["mean_score_raw"], 0.5)
        self.assertEqual(metrics["pub_type_accuracy"], 0.5)
        self.assertIn("by_script", metrics)
        self.assertIn("by_publication_type", metrics)
        self.assertIn("by_edge_case_tag", metrics)
        self.assertIn("ojs_pop_weighted_score", metrics)
        self.assertIn("ref_bf16_parity", metrics)

    def test_evaluate_predictions_handles_non_schema_types_and_finish_reasons(self) -> None:
        gold = {
            "authors": [{"surname": "Smith", "given_names": "J."}],
            "collab": None,
            "article_title": "Title",
            "source": "Journal",
            "year": "2020",
            "volume": "1",
            "issue": None,
            "fpage": "1",
            "lpage": "5",
            "doi": None,
            "pmid": None,
            "publication_type": "journal",
        }
        rows = [
            {"id": "m1", "script": "ascii_latin", "gold_parsed": gold},
            {"id": "m2", "script": "ascii_latin", "gold_parsed": gold},
            {"id": "m3", "script": "ascii_latin", "gold_parsed": gold},
        ]
        bad_typed_preds = [
            {"article_title": 2020, "source": "Journal", "publication_type": "journal"},
            {"authors": 42, "source": "Journal", "publication_type": "journal"},
            {
                "authors": [{"surname": 123, "given_names": True}],
                "collab": ["Org"],
                "year": True,
                "publication_type": "journal",
            },
        ]
        res = evaluate_predictions(
            rows,
            bad_typed_preds,
            output_token_counts=[384, 50, 40],
            finish_reasons=["stop", "length", "stop"],
            max_tokens=384,
        )
        self.assertEqual(res["num_rows"], 3)
        self.assertEqual(res["valid_json_count"], 3)
        self.assertEqual(res["schema_valid_count"], 0)
        # Row 0 hits output_tokens >= 384 (selective_guided_retry=False ceiling) and row 1 has finish_reason=="length".
        self.assertEqual(res["truncation_count"], 2)

        # Segmentation validator rejects empty ref_starts, extra keys, and unsorted/out-of-span starts.
        self.assertFalse(is_valid_segmentation_prediction({"start": 10, "end": 20, "ref_starts": []}))
        self.assertFalse(is_valid_segmentation_prediction({"start": 1, "end": 5, "ref_starts": [3, 1]}))
        self.assertFalse(is_valid_segmentation_prediction({"start": 1, "end": 5, "ref_starts": [1, 1]}))
        self.assertFalse(is_valid_segmentation_prediction({"start": 1, "end": 5, "ref_starts": [1, 6]}))
        self.assertFalse(
            is_valid_segmentation_prediction({"start": 1, "end": 5, "ref_starts": [1], "extra": True})
        )

    def test_segmentation_scorer_and_synthetic_eval_builder(self) -> None:
        golds = [
            {"start": 10, "end": 19, "ref_starts": [10, 12, 15, 18]},
            {"start": None, "end": None, "ref_starts": []},
            {"start": 5, "end": 8, "ref_starts": [5, 7]},
            {"start": None, "end": None, "ref_starts": []},
        ]
        preds = [
            {"start": 10, "end": 19, "ref_starts": [10, 12, 15, 18]},  # exact TP
            {"start": None, "end": None, "ref_starts": []},            # exact TN
            {"start": 5, "end": 10, "ref_starts": [5, 8]},             # partial overlap TP
            None,                                                      # invalid JSON -> TN presence, 0 IoU
        ]
        res = score_segmentation(preds, golds)
        self.assertEqual(res["num_docs"], 4)
        self.assertEqual(res["valid_json_rate"], 0.75)
        self.assertEqual(res["reference_presence_f1"], 1.0)
        self.assertEqual(res["presence_confusion"], {"tp": 2, "fp": 0, "fn": 0, "tn": 2})
        self.assertGreater(res["mean_span_iou"], 0.6)
        self.assertGreater(res["mean_exact_ref_starts_f1"], 0.5)

        synth = build_synthetic_segmentation_eval(num_docs=18, seed=7, num_zero_ref=3)
        self.assertEqual(len(synth), 18)
        self.assertEqual(sum(1 for d in synth if d["gold"]["start"] is None), 3)
        self.assertEqual(len({d["script"] for d in synth}), 6)
        perfect = score_segmentation([d["gold"] for d in synth], [d["gold"] for d in synth])
        self.assertEqual(perfect["reference_presence_f1"], 1.0)
        self.assertEqual(perfect["mean_span_iou"], 1.0)
        self.assertEqual(perfect["mean_exact_ref_starts_f1"], 1.0)

    def test_score_predictions_file_citation_and_segmentation(self) -> None:
        gold_obj = {
            "authors": [{"surname": "Doe", "given_names": "J."}],
            "collab": None,
            "article_title": "Paper",
            "source": "Journal",
            "year": "2022",
            "volume": None,
            "issue": None,
            "fpage": None,
            "lpage": None,
            "doi": None,
            "pmid": None,
            "publication_type": "journal",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            gold_file = Path(tmpdir) / "gold.jsonl"
            pred_file = Path(tmpdir) / "preds.jsonl"
            gold_file.write_text(
                json.dumps({"id": "c1", "script": "ascii_latin", "gold_parsed": gold_obj}) + "\n",
                encoding="utf-8",
            )
            pred_file.write_text(
                json.dumps({"citation_id": "c1", "parsed": gold_obj}) + "\n",
                encoding="utf-8",
            )
            scored = score_predictions_file(pred_file, gold_file, task="citation")
            self.assertEqual(scored["mean_score_raw"], 1.0)
            self.assertEqual(scored["valid_json_rate"], 1.0)

            seg_gold = Path(tmpdir) / "seg_gold.jsonl"
            seg_pred = Path(tmpdir) / "seg_pred.jsonl"
            seg_gold.write_text(
                json.dumps({"doc_id": "d1", "gold": {"start": 1, "end": 4, "ref_starts": [1, 3]}}) + "\n",
                encoding="utf-8",
            )
            seg_pred.write_text(
                json.dumps({"doc_id": "d1", "start": 1, "end": 4, "ref_starts": [1, 3]}) + "\n",
                encoding="utf-8",
            )
            seg_scored = score_predictions_file(seg_pred, seg_gold, task="segmentation")
            self.assertEqual(seg_scored["mean_exact_ref_starts_f1"], 1.0)

            # Integer id=0 must be preserved for ID alignment in both citation and segmentation tasks.
            gold_obj_2 = dict(
                gold_obj,
                authors=[{"surname": "Patel", "given_names": "R."}],
                article_title="Different Study",
                source="Other Journal",
                year="2024",
            )
            zero_gold = Path(tmpdir) / "zero_gold.jsonl"
            zero_pred = Path(tmpdir) / "zero_pred.jsonl"
            zero_gold.write_text(
                json.dumps({"id": 0, "script": "ascii_latin", "gold_parsed": gold_obj}) + "\n"
                + json.dumps({"id": 1, "script": "ascii_latin", "gold_parsed": gold_obj_2}) + "\n",
                encoding="utf-8",
            )
            zero_pred.write_text(
                json.dumps({"id": 1, "parsed": gold_obj_2}) + "\n"
                + json.dumps({"id": 0, "parsed": gold_obj}) + "\n",
                encoding="utf-8",
            )
            zero_report = run_evaluation(predictions_path=zero_pred, gold_path=zero_gold)
            self.assertEqual(zero_report["task"], "citation")
            self.assertEqual(zero_report["predictions_eval"]["mean_score_raw"], 1.0)

            seg_zero_gold = Path(tmpdir) / "seg_zero_gold.jsonl"
            seg_zero_pred = Path(tmpdir) / "seg_zero_pred.jsonl"
            seg_zero_gold.write_text(
                json.dumps({"id": 0, "gold": {"start": 1, "end": 4, "ref_starts": [1, 3]}}) + "\n"
                + json.dumps({"id": 1, "gold": {"start": 2, "end": 5, "ref_starts": [2]}}) + "\n",
                encoding="utf-8",
            )
            seg_zero_pred.write_text(
                json.dumps({"id": 1, "start": 2, "end": 5, "ref_starts": [2]}) + "\n"
                + json.dumps({"id": 0, "start": 1, "end": 4, "ref_starts": [1, 3]}) + "\n",
                encoding="utf-8",
            )
            seg_zero_scored = score_predictions_file(seg_zero_pred, seg_zero_gold, task="segmentation")
            self.assertEqual(seg_zero_scored["mean_exact_ref_starts_f1"], 1.0)

            # Mismatched segmentation prediction count raises ValueError instead of IndexError.
            seg_short_pred = Path(tmpdir) / "seg_short_pred.jsonl"
            seg_short_pred.write_text(
                json.dumps({"id": 0, "start": 1, "end": 4, "ref_starts": [1, 3]}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                score_predictions_file(seg_short_pred, seg_zero_gold, task="segmentation")

    def test_verify_all_6691_ground_truth_scores_when_dataset_present(self) -> None:
        if not (WORKSPACE_EVAL_DIR / "ojs_test.jsonl").is_file():
            self.skipTest(f"Local benchmark dataset not found at {WORKSPACE_EVAL_DIR}")

        report = verify_benchmark_dataset(WORKSPACE_EVAL_DIR)
        self.assertEqual(report["total_checked"], 6691)
        self.assertEqual(report["mismatches"], 0)
        self.assertEqual(report["ojs_stratified"]["multilingual_raw"], 0.9439)
        self.assertEqual(report["ojs_pop_weighted"]["multilingual_raw"], 0.9523)
        self.assertEqual(report["pmc_unseen_journals"]["multilingual_raw"], 0.9845)
        self.assertEqual(report["pmc_unseen_journals"]["multilingual_canon"], 0.9865)

        md = format_eval_markdown({"verify_dataset": report})
        self.assertIn("6691", md)
        self.assertIn("0.9439", md)

    def test_coalesced_citation_eval_and_split_gpu_parallel_all(self) -> None:
        gold_ojs_1 = {
            "authors": [{"surname": "Smith", "given_names": "J."}],
            "collab": None,
            "article_title": "OJS One",
            "source": "OJS Journal",
            "year": "2020",
            "volume": "1",
            "issue": None,
            "fpage": "1",
            "lpage": "10",
            "doi": None,
            "pmid": None,
            "publication_type": "journal",
        }
        gold_ojs_2 = dict(gold_ojs_1, article_title="OJS Two", year="2021")
        gold_pmc_1 = dict(gold_ojs_1, article_title="PMC One", source="PMC Journal")
        gold_pmc_2 = dict(gold_ojs_1, article_title="PMC Two", source="PMC Journal")
        by_raw = {
            "Raw OJS 1": gold_ojs_1,
            "Raw OJS 2": gold_ojs_2,
            "Raw PMC 1": gold_pmc_1,
            "Raw PMC 2": gold_pmc_2,
        }

        class _GoldParseEngine:
            def generate_with_retry(self, prompts: Sequence[str], **kwargs: Any) -> list[GenerationOutput]:
                outs: list[GenerationOutput] = []
                for p in prompts:
                    user_seg = p.split("<|im_start|>user\n", 1)[-1].split("<|im_end|>", 1)[0]
                    outs.append(GenerationOutput(text=json.dumps(by_raw[user_seg]), output_tokens=30))
                return outs

        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            (d / "ojs_test.jsonl").write_text(
                json.dumps({"id": "o1", "script": "ascii_latin", "raw_citation": "Raw OJS 1", "gold_parsed": gold_ojs_1}) + "\n"
                + json.dumps({"id": "o2", "script": "cyrillic", "raw_citation": "Raw OJS 2", "gold_parsed": gold_ojs_2}) + "\n",
                encoding="utf-8",
            )
            (d / "pmc_test.jsonl").write_text(
                json.dumps({"id": "p1", "script": "ascii_latin", "raw_citation": "Raw PMC 1", "gold_parsed": gold_pmc_1}) + "\n"
                + json.dumps({"id": "p2", "script": "ascii_latin", "raw_citation": "Raw PMC 2", "gold_parsed": gold_pmc_2}) + "\n",
                encoding="utf-8",
            )

            parse_calls: list[int] = []

            def _spy_parse_citations(inputs: Any, **kwargs: Any) -> Any:
                parse_calls.append(len(inputs))
                return real_parse_citations(inputs, **kwargs)

            # Missing split fails before invoking parse_citations.
            with patch("citation_reference_inference.pipeline.parse_citations", side_effect=_spy_parse_citations):
                with self.assertRaises(FileNotFoundError):
                    run_evaluation(
                        task="citation",
                        dataset_dir=d,
                        splits=("ojs_test", "missing_split"),
                        parse_engine=_GoldParseEngine(),
                    )
            self.assertEqual(parse_calls, [])

            # Multiple splits coalesce into a single parse_citations call.
            with patch("citation_reference_inference.pipeline.parse_citations", side_effect=_spy_parse_citations):
                report = run_evaluation(
                    task="citation",
                    dataset_dir=d,
                    splits=("ojs_test", "pmc_test"),
                    parse_engine=_GoldParseEngine(),
                )
            self.assertEqual(parse_calls, [4])
            self.assertEqual(report["citation"]["ojs_test"]["mean_score_raw"], 1.0)
            self.assertIn("ojs_pop_weighted_score", report["citation"]["ojs_test"])
            self.assertEqual(report["citation"]["pmc_test"]["mean_score_raw"], 1.0)
            self.assertNotIn("ojs_pop_weighted_score", report["citation"]["pmc_test"])

            # task="all" caches ojs_test rows and boots split GPU pools concurrently on >= 2 GPUs.
            h200_2 = [
                GPUInfo(0, "NVIDIA H200", 141_000, (9, 0)),
                GPUInfo(1, "NVIDIA H200", 141_000, (9, 0)),
            ]
            boot_events: list[str] = []
            read_files: list[str] = []
            orig_load_jsonl = __import__(
                "citation_reference_inference.eval.runner", fromlist=["_load_jsonl"]
            )._load_jsonl

            def _spy_load_jsonl(path: Path) -> list[dict[str, Any]]:
                read_files.append(path.name)
                return orig_load_jsonl(path)

            class _FakeEvalDP:
                def __init__(self, stage_cfg: Any, **kwargs: Any) -> None:
                    self.stage = stage_cfg.stage
                    boot_events.append(f"init:{self.stage}:{list(kwargs['gpu_ids'])}")

                def wait_ready(self) -> None:
                    boot_events.append(f"ready:{self.stage}")

                def generate_chat_with_retry(
                    self,
                    system_prompt: str,
                    user_contents: Sequence[str],
                    **kwargs: Any,
                ) -> list[GenerationOutput]:
                    if self.stage == "citation":
                        return [
                            GenerationOutput(text=json.dumps(by_raw[u]), output_tokens=25)
                            for u in user_contents
                        ]
                    return [
                        GenerationOutput(
                            text=json.dumps({"start": None, "end": None, "ref_starts": []}),
                            output_tokens=10,
                        )
                        for _ in user_contents
                    ]

                def close(self) -> None:
                    boot_events.append(f"close:{self.stage}")

            with (
                patch("citation_reference_inference.eval.runner._load_jsonl", side_effect=_spy_load_jsonl),
                patch(
                    "citation_reference_inference.eval.runner.verify_dataset_scores",
                    return_value={
                        "total_checked": 0,
                        "mismatches": 0,
                        "ojs_stratified": {"n": 0, "grobid_crf": 0.0, "pmc_dr_grpo_canon": 0.0, "multilingual_raw": 0.0},
                        "ojs_pop_weighted": {"n": 0, "grobid_crf": 0.0, "pmc_dr_grpo_canon": 0.0, "multilingual_raw": 0.0},
                        "pmc_unseen_journals": {"n": 0, "grobid_crf": 0.0, "pmc_dr_grpo_canon": 0.0, "multilingual_raw": 0.0},
                    },
                ),
                patch("citation_reference_inference.gpu.detect_gpus", return_value=h200_2),
                patch("citation_reference_inference.gpu.get_physical_gpu_ids", return_value=[0, 1]),
                patch("citation_reference_inference.offline.DataParallelOfflineEngine", _FakeEvalDP),
            ):
                all_report = run_evaluation(
                    task="all",
                    dataset_dir=d,
                    splits=("ojs_test", "pmc_test"),
                    backend="offline",
                    num_seg_docs=6,
                )

            self.assertEqual(read_files.count("ojs_test.jsonl"), 1)
            self.assertEqual(
                boot_events[:4],
                [
                    "init:segmentation:[0]",
                    "init:citation:[1]",
                    "ready:segmentation",
                    "ready:citation",
                ],
            )
            self.assertIn("close:segmentation", boot_events)
            self.assertIn("close:citation", boot_events)
            self.assertEqual(all_report["citation"]["ojs_test"]["mean_score_raw"], 1.0)
            self.assertEqual(all_report["segmentation"]["num_docs"], 6)

            # Multi-GPU eval teardown cancels, closes both pools, and joins eval-parallel threads on error.
            seg_enter = threading.Event()
            seg_unblock = threading.Event()
            teardown_events: list[str] = []

            class _FailingEvalDP:
                def __init__(self, stage_cfg: Any, **kwargs: Any) -> None:
                    self.stage = stage_cfg.stage

                def wait_ready(self) -> None:
                    return

                def generate_chat_with_retry(
                    self,
                    system_prompt: str,
                    user_contents: Sequence[str],
                    **kwargs: Any,
                ) -> list[GenerationOutput]:
                    if self.stage == "segmentation":
                        seg_enter.set()
                        seg_unblock.wait(timeout=5.0)
                        raise RuntimeError("seg aborted on close")
                    seg_enter.wait(timeout=5.0)
                    raise RuntimeError("simulated citation eval error")

                def close(self) -> None:
                    teardown_events.append(f"close:{self.stage}")
                    if self.stage == "segmentation":
                        seg_unblock.set()

            with (
                patch(
                    "citation_reference_inference.eval.runner.verify_dataset_scores",
                    return_value={
                        "total_checked": 0,
                        "mismatches": 0,
                        "ojs_stratified": {"n": 0, "grobid_crf": 0.0, "pmc_dr_grpo_canon": 0.0, "multilingual_raw": 0.0},
                        "ojs_pop_weighted": {"n": 0, "grobid_crf": 0.0, "pmc_dr_grpo_canon": 0.0, "multilingual_raw": 0.0},
                        "pmc_unseen_journals": {"n": 0, "grobid_crf": 0.0, "pmc_dr_grpo_canon": 0.0, "multilingual_raw": 0.0},
                    },
                ),
                patch("citation_reference_inference.gpu.detect_gpus", return_value=h200_2),
                patch("citation_reference_inference.gpu.get_physical_gpu_ids", return_value=[0, 1]),
                patch("citation_reference_inference.offline.DataParallelOfflineEngine", _FailingEvalDP),
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated citation eval error"):
                    run_evaluation(
                        task="all",
                        dataset_dir=d,
                        splits=("ojs_test",),
                        backend="offline",
                        num_seg_docs=4,
                    )

            self.assertIn("close:segmentation", teardown_events)
            self.assertIn("close:citation", teardown_events)
            alive_eval_threads = [
                t for t in threading.enumerate() if t.name.startswith("eval-parallel") and t.is_alive()
            ]
            self.assertEqual(alive_eval_threads, [])


if __name__ == "__main__":
    unittest.main()
