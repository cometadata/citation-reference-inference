"""Tests for CLI subcommands: segment, parse, pipeline, and eval."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
from typing import Any
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from citation_reference_inference.cli import main
from citation_reference_inference.pipeline import (
    DocumentPipelineResult,
    ParsedCitationResult,
    SegmentationResult,
)
from citation_reference_inference.server import OpenAIVLLMClient

WORKSPACE_EVAL_DIR = (
    REPO_ROOT.parent / "data" / "multilingual-ojs-citation-parsing-eval" / "data"
)

MOCK_JATS = {
    "authors": [{"surname": "Coffey", "given_names": "Amanda"}],
    "collab": None,
    "article_title": None,
    "source": "The Ethnographic Self",
    "year": "1999",
    "volume": None,
    "issue": None,
    "fpage": None,
    "lpage": None,
    "doi": None,
    "pmid": None,
    "publication_type": "book",
}


def _can_connect_loopback() -> bool:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        cli.settimeout(0.2)
        cli.connect(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        cli.close()
        srv.close()


class TestCLI(unittest.TestCase):
    def test_cli_segment_dispatches_flags(self) -> None:
        fake_res = [
            SegmentationResult(
                doc_id="doc1",
                source_path="doc1.pdf",
                num_blocks=10,
                num_windows=1,
                start=2,
                end=5,
                ref_starts=[2, 4],
                references=[{"ref_index": 0, "block_start": 2, "block_end": 3, "raw_citation": "Ref 1"}],
                valid_json=True,
            )
        ]
        buf = io.StringIO()
        with patch("citation_reference_inference.cli.segment_references", return_value=fake_res) as mock_seg:
            with redirect_stdout(buf):
                rc = main(
                    [
                        "segment",
                        "sample.pdf",
                        "--backend",
                        "server",
                        "--base-url",
                        "http://127.0.0.1:8100",
                        "--precision",
                        "bf16",
                        "--window-max-tokens",
                        "12000",
                        "--overlap-blocks",
                        "20",
                        "--no-guided-retry",
                        "--json",
                    ]
                )
        self.assertEqual(rc, 0)
        mock_seg.assert_called_once()
        _, kwargs = mock_seg.call_args
        self.assertEqual(kwargs["backend"], "server")
        self.assertEqual(kwargs["base_url"], "http://127.0.0.1:8100")
        self.assertEqual(kwargs["precision"], "bf16")
        self.assertEqual(kwargs["window_max_tokens"], 12000)
        self.assertEqual(kwargs["overlap_blocks"], 20)
        self.assertFalse(kwargs["selective_guided_retry"])
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload[0]["doc_id"], "doc1")

    def test_cli_parse_end_to_end_against_local_server(self) -> None:
        # 1) Always run full CLI -> parse_citations -> OpenAIVLLMClient via in-memory transport (sandbox-safe).
        def _transport(
            _url: str,
            _headers: dict[str, str],
            _payload: dict[str, Any],
            _timeout_s: float,
        ) -> dict[str, Any]:
            return {
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": json.dumps(MOCK_JATS)},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 90, "completion_tokens": 35},
            }

        real_client_cls = OpenAIVLLMClient

        def _client_with_transport(*args: Any, **kwargs: Any) -> OpenAIVLLMClient:
            kwargs["transport"] = _transport
            return real_client_cls(*args, **kwargs)

        buf = io.StringIO()
        with patch("citation_reference_inference.pipeline.OpenAIVLLMClient", side_effect=_client_with_transport):
            with redirect_stdout(buf):
                rc = main(
                    [
                        "parse",
                        "Coffey Amanda (1999) The Ethnographic Self. London: Sage.",
                        "--backend",
                        "server",
                        "--base-url",
                        "http://127.0.0.1:8101",
                        "--json",
                    ]
                )
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(len(parsed), 1)
        self.assertTrue(parsed[0]["schema_valid"])
        self.assertEqual(parsed[0]["parsed"]["source"], "The Ethnographic Self")

        # 2) Also verify live loopback TCP socket round-trip when the environment permits loopback connects.
        if not _can_connect_loopback():
            return

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                resp = {
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": json.dumps(MOCK_JATS)},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 90, "completion_tokens": 35},
                }
                encoded = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        buf_live = io.StringIO()
        try:
            with redirect_stdout(buf_live):
                rc_live = main(
                    [
                        "parse",
                        "Coffey Amanda (1999) The Ethnographic Self. London: Sage.",
                        "--backend",
                        "server",
                        "--base-url",
                        f"http://127.0.0.1:{port}",
                        "--json",
                    ]
                )
            self.assertEqual(rc_live, 0)
            parsed_live = json.loads(buf_live.getvalue())
            self.assertEqual(len(parsed_live), 1)
            self.assertTrue(parsed_live[0]["schema_valid"])
            self.assertEqual(parsed_live[0]["parsed"]["source"], "The Ethnographic Self")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5.0)

    def test_cli_preserves_yaml_config_writes_jsonl_file_and_handles_missing_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_yaml = Path(tmpdir) / "custom.yaml"
            custom_yaml.write_text(
                "name: custom_cli\n"
                "mitigations:\n"
                "  sliding_window_max_tokens: 9000\n"
                "  sliding_window_overlap_blocks: 12\n"
                "execution:\n"
                "  pdf_chunk_size: 33\n"
                "  shard_size: 777\n",
                encoding="utf-8",
            )
            seg = SegmentationResult("doc1", None, 4, 1, 1, 2, [1], [], True)
            cit = ParsedCitationResult("doc1::ref_0000", "Ref", MOCK_JATS, json.dumps(MOCK_JATS), True, True)
            fake_pipe_res = [DocumentPipelineResult("doc1", None, seg, [cit])]

            # Omitting numeric flags on CLI must NOT overwrite custom.yaml values.
            buf = io.StringIO()
            with patch("citation_reference_inference.cli.run_pipeline", return_value=fake_pipe_res) as mock_pipe:
                with redirect_stdout(buf):
                    rc = main(["pipeline", "./pdfs", "--config", str(custom_yaml)])
            self.assertEqual(rc, 0)
            _, kwargs = mock_pipe.call_args
            self.assertIsNone(kwargs["pdf_chunk_size"])
            self.assertIsNone(kwargs["super_chunk_docs"])
            self.assertIsNone(kwargs["shard_size"])
            self.assertIsNone(kwargs["window_max_tokens"])
            self.assertIsNone(kwargs["overlap_blocks"])
            self.assertEqual(kwargs["config"].execution.pdf_chunk_size, 33)
            self.assertEqual(kwargs["config"].execution.shard_size, 777)
            self.assertEqual(kwargs["config"].mitigations.sliding_window_max_tokens, 9000)
            self.assertEqual(kwargs["config"].mitigations.sliding_window_overlap_blocks, 12)

            # Passing --output out.jsonl writes a regular JSONL file rather than creating a directory.
            out_jsonl = Path(tmpdir) / "out.jsonl"
            buf_out = io.StringIO()
            with patch("citation_reference_inference.cli.parse_citations", return_value=[cit]) as mock_parse:
                with redirect_stdout(buf_out):
                    rc_out = main(["parse", "Smith (2020).", "--output", str(out_jsonl)])
            self.assertEqual(rc_out, 0)
            self.assertIsNone(mock_parse.call_args.kwargs["output_dir"])
            self.assertTrue(out_jsonl.is_file())
            lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(lines), 1)
            self.assertEqual(lines[0]["citation_id"], "doc1::ref_0000")

            # Missing input file produces exit code 1 with a concise stderr message.
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc_err = main(["parse", str(Path(tmpdir) / "does_not_exist.jsonl")])
            self.assertEqual(rc_err, 1)
            self.assertIn("Error:", err_buf.getvalue())

    def test_cli_pipeline_dispatches_flags(self) -> None:
        seg = SegmentationResult("doc1", None, 4, 1, 1, 2, [1], [], True)
        cit = ParsedCitationResult("doc1::ref_0000", "Ref", MOCK_JATS, json.dumps(MOCK_JATS), True, True)
        fake_res = [DocumentPipelineResult("doc1", None, seg, [cit])]
        buf = io.StringIO()
        with patch("citation_reference_inference.cli.run_pipeline", return_value=fake_res) as mock_pipe:
            with redirect_stdout(buf):
                rc = main(
                    [
                        "pipeline",
                        "./pdfs",
                        "--output",
                        "./out",
                        "--hf-repo",
                        "org/repo",
                        "--public",
                        "--pdf-chunk-size",
                        "250",
                        "--super-chunk-docs",
                        "600",
                        "--shard-size",
                        "10000",
                        "--dual-resident",
                        "--presplit-merged",
                    ]
                )
        self.assertEqual(rc, 0)
        _, kwargs = mock_pipe.call_args
        self.assertEqual(kwargs["hf_repo"], "org/repo")
        self.assertFalse(kwargs["private"])
        self.assertEqual(kwargs["pdf_chunk_size"], 250)
        self.assertEqual(kwargs["super_chunk_docs"], 600)
        self.assertEqual(kwargs["shard_size"], 10000)
        self.assertTrue(kwargs["dual_resident"])
        self.assertTrue(kwargs["presplit_merged"])
        self.assertIn("Processed 1 document(s); parsed 1 citation(s).", buf.getvalue())

    def test_cli_eval_predictions_and_verify_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            gold_path = Path(tmpdir) / "gold.jsonl"
            pred_path = Path(tmpdir) / "preds.jsonl"
            out_path = Path(tmpdir) / "report.json"
            gold_path.write_text(
                json.dumps({"id": "c1", "script": "ascii_latin", "gold_parsed": MOCK_JATS}) + "\n",
                encoding="utf-8",
            )
            pred_path.write_text(
                json.dumps({"id": "c1", "parsed": MOCK_JATS}) + "\n",
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(
                    [
                        "eval",
                        "--predictions",
                        str(pred_path),
                        "--gold",
                        str(gold_path),
                        "--output",
                        str(out_path),
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)
            rep = json.loads(buf.getvalue())
            self.assertEqual(rep["predictions_eval"]["mean_score_raw"], 1.0)
            self.assertTrue(out_path.is_file())

        if (WORKSPACE_EVAL_DIR / "ojs_test.jsonl").is_file():
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = main(
                    [
                        "eval",
                        "--task",
                        "verify-dataset",
                        "--dataset-dir",
                        str(WORKSPACE_EVAL_DIR),
                        "--json",
                    ]
                )
            self.assertEqual(rc2, 0)
            rep2 = json.loads(buf2.getvalue())
            self.assertEqual(rep2["verify_dataset"]["total_checked"], 6691)
            self.assertEqual(rep2["verify_dataset"]["mismatches"], 0)


if __name__ == "__main__":
    unittest.main()
