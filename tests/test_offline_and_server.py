"""Tests for offline vLLM engine fallbacks, guided-JSON retry, DP, and server HTTP client."""

from __future__ import annotations

from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
from typing import Any
import unittest
from unittest.mock import patch
import urllib.error

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from citation_reference_inference.config import default_citation_config, default_segmentation_config
from citation_reference_inference.gpu import GPUInfo
from citation_reference_inference.offline import (
    DataParallelOfflineEngine,
    GenerationOutput,
    OfflineVLLMEngine,
    build_sampling_params,
    filter_vllm_engine_kwargs,
    needs_guided_retry,
)
from citation_reference_inference.server import (
    OpenAIVLLMClient,
    _normalize_completions_url,
    build_vllm_serve_command,
    wait_for_server,
)

VALID_CITATION_JSON = json.dumps(
    {
        "authors": [{"surname": "Smith", "given_names": "J."}],
        "collab": None,
        "article_title": "Test Title",
        "source": "Journal of Tests",
        "year": "2024",
        "volume": "10",
        "issue": "2",
        "fpage": "1",
        "lpage": "10",
        "doi": "10.1234/test.1",
        "pmid": None,
        "publication_type": "journal",
    }
)


@dataclass
class _FakeStructuredOutputsParams:
    json: Any


@dataclass
class _FakeGuidedDecodingParams:
    json: Any


class _FakeSamplingParams:
    def __init__(
        self,
        temperature: float = 0.0,
        max_tokens: int = 512,
        structured_outputs: Any = None,
    ) -> None:
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.structured_outputs = structured_outputs


class _FakeLegacySamplingParams:
    def __init__(
        self,
        temperature: float = 0.0,
        max_tokens: int = 512,
        guided_decoding: Any = None,
    ) -> None:
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.guided_decoding = guided_decoding


class _FakePlainSamplingParams:
    def __init__(self, temperature: float = 0.0, max_tokens: int = 512) -> None:
        self.temperature = temperature
        self.max_tokens = max_tokens


@dataclass
class _FakeCompletion:
    text: str
    token_ids: list[int]
    finish_reason: str = "stop"


@dataclass
class _FakeRequestOutput:
    outputs: list[_FakeCompletion]
    prompt_token_ids: list[int]


@dataclass
class _FakeEngineArgs:
    model: str = ""
    dtype: str = "auto"
    max_model_len: int = 2048
    enable_prefix_caching: bool = True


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


def _spawn_worker_crash_on_init(
    physical_gpu_id: Any,
    _stage_cfg: Any,
    _gpu_info: Any,
    req_q: Any,
    resp_q: Any,
) -> None:
    if str(physical_gpu_id) == "0":
        os._exit(1)
    resp_q.put(("ready", physical_gpu_id, {"gpu": physical_gpu_id}))
    req_q.get()


def _spawn_worker_init_error(
    physical_gpu_id: Any,
    _stage_cfg: Any,
    _gpu_info: Any,
    req_q: Any,
    resp_q: Any,
) -> None:
    if str(physical_gpu_id) == "0":
        resp_q.put(("error", physical_gpu_id, "RuntimeError: simulated init error"))
        return
    resp_q.put(("ready", physical_gpu_id, {"gpu": physical_gpu_id}))
    req_q.get()


def _spawn_worker_crash_on_batch(
    physical_gpu_id: Any,
    _stage_cfg: Any,
    _gpu_info: Any,
    req_q: Any,
    resp_q: Any,
) -> None:
    resp_q.put(("ready", physical_gpu_id, {"gpu": physical_gpu_id}))
    while True:
        msg = req_q.get()
        if msg is None:
            return
        batch_id, prompts, _kwargs = msg
        if str(physical_gpu_id) == "0":
            os._exit(1)
        resp_q.put(("result", batch_id, [GenerationOutput(text=VALID_CITATION_JSON) for _ in prompts]))


class TestOfflineVLLMEngine(unittest.TestCase):
    def test_filter_vllm_engine_kwargs_explicit_and_var_kw(self) -> None:
        class _RestrictedLLM:
            def __init__(self, model: str, dtype: str = "bfloat16", max_model_len: int = 2048) -> None:
                self.model = model
                self.dtype = dtype
                self.max_model_len = max_model_len

        filtered, dropped = filter_vllm_engine_kwargs(
            _RestrictedLLM,
            {
                "dtype": "bfloat16",
                "max_model_len": 2048,
                "kv_cache_dtype": "fp8",
                "enable_chunked_prefill": True,
            },
        )
        self.assertEqual(filtered, {"dtype": "bfloat16", "max_model_len": 2048})
        self.assertEqual(sorted(dropped), ["enable_chunked_prefill", "kv_cache_dtype"])

        class _VarKwLLM:
            def __init__(self, model: str, **kwargs: Any) -> None:
                self.model = model
                self.kwargs = kwargs

        f2, d2 = filter_vllm_engine_kwargs(
            _VarKwLLM,
            {"dtype": "bfloat16", "enable_prefix_caching": True, "unsupported_flag": 99},
            engine_args_cls=_FakeEngineArgs,
        )
        self.assertEqual(f2, {"dtype": "bfloat16", "enable_prefix_caching": True})
        self.assertEqual(d2, ["unsupported_flag"])

        class _VarKwEngineArgs:
            def __init__(self, model: str = "", **kwargs: Any) -> None:
                self.model = model
                self.kwargs = kwargs

        f3, d3 = filter_vllm_engine_kwargs(
            _VarKwLLM,
            {"dtype": "bfloat16", "kv_cache_dtype": "fp8", "max_num_seqs": 512},
            engine_args_cls=_VarKwEngineArgs,
        )
        self.assertEqual(f3, {"dtype": "bfloat16", "kv_cache_dtype": "fp8", "max_num_seqs": 512})
        self.assertEqual(d3, [])

    def test_kv_cache_fp8_to_auto_and_bf16_fallbacks(self) -> None:
        h200 = [GPUInfo(index=0, name="NVIDIA H200", vram_mb=141_000, compute_capability=(9, 0))]
        stage_cfg = default_citation_config()

        seen_attempts: list[dict[str, Any]] = []

        class _RejectFP8KV:
            def __init__(self, model: str, **kwargs: Any) -> None:
                seen_attempts.append(dict(kwargs))
                if kwargs.get("kv_cache_dtype") == "fp8":
                    raise RuntimeError("FlashInfer backend rejected kv_cache_dtype=fp8")
                self.model = model

            def generate(self, prompts: list[str], sp: Any) -> list[Any]:
                return [
                    _FakeRequestOutput([_FakeCompletion(VALID_CITATION_JSON, [1, 2])], [1])
                    for _ in prompts
                ]

        eng = OfflineVLLMEngine(
            stage_cfg,
            gpus=h200,
            llm_cls=_RejectFP8KV,
            sampling_params_cls=_FakeSamplingParams,
        )
        self.assertEqual(len(seen_attempts), 2)
        self.assertEqual(eng.init_metadata["selected_attempt"], "kv_cache_auto_fallback")
        self.assertEqual(eng.init_metadata["kv_cache_dtype_actual"], "auto")
        self.assertEqual(eng.init_metadata["precision_actual"], "fp8")
        eng.close()

        bf16_attempts: list[dict[str, Any]] = []

        class _RejectAllFP8:
            def __init__(self, model: str, **kwargs: Any) -> None:
                bf16_attempts.append(dict(kwargs))
                if kwargs.get("quantization") == "fp8":
                    raise RuntimeError("FP8 kernels unavailable")
                self.model = model

            def generate(self, prompts: list[str], sp: Any) -> list[Any]:
                return []

        eng2 = OfflineVLLMEngine(
            stage_cfg,
            gpus=h200,
            llm_cls=_RejectAllFP8,
            sampling_params_cls=_FakeSamplingParams,
        )
        self.assertEqual(eng2.init_metadata["selected_attempt"], "bf16_precision_fallback")
        self.assertEqual(eng2.init_metadata["precision_actual"], "bf16")
        # H200 FP8 uses max_num_seqs=1024; BF16 fallback must scale down to 512 and 16384.
        self.assertEqual(bf16_attempts[0]["max_num_seqs"], 1024)
        self.assertEqual(eng2.init_metadata["used_engine_kwargs"]["max_num_seqs"], 512)
        self.assertEqual(eng2.init_metadata["used_engine_kwargs"]["max_num_batched_tokens"], 16384)
        eng2.close()

    def test_sampling_params_structured_guided_and_graceful_fallback(self) -> None:
        schema = {"type": "object", "properties": {"x": {"type": "integer"}}}
        sp1, api1 = build_sampling_params(
            512,
            0.0,
            schema,
            sampling_params_cls=_FakeSamplingParams,
            structured_outputs_cls=_FakeStructuredOutputsParams,
            guided_decoding_cls=_FakeGuidedDecodingParams,
        )
        self.assertEqual(api1, "StructuredOutputsParams")
        self.assertIsNotNone(sp1.structured_outputs)

        sp2, api2 = build_sampling_params(
            512,
            0.0,
            schema,
            sampling_params_cls=_FakeLegacySamplingParams,
            structured_outputs_cls=_FakeStructuredOutputsParams,
            guided_decoding_cls=_FakeGuidedDecodingParams,
        )
        self.assertEqual(api2, "GuidedDecodingParams")
        self.assertIsNotNone(sp2.guided_decoding)

        sp3, api3 = build_sampling_params(
            512,
            0.0,
            schema,
            sampling_params_cls=_FakePlainSamplingParams,
        )
        self.assertIsNone(api3)
        self.assertEqual(sp3.max_tokens, 512)

    def test_two_pass_length_sorted_and_selective_guided_retry(self) -> None:
        h200 = [GPUInfo(index=0, name="NVIDIA H200", vram_mb=141_000, compute_capability=(9, 0))]
        calls: list[tuple[list[str], _FakeSamplingParams]] = []

        class _TwoPassLLM:
            def __init__(self, model: str, **kwargs: Any) -> None:
                self.model = model

            def generate(self, prompts: list[str], sp: _FakeSamplingParams, use_tqdm: bool = False) -> list[Any]:
                calls.append((list(prompts), sp))
                outs: list[Any] = []
                for p in prompts:
                    if sp.structured_outputs is None:
                        if "BAD_JSON" in p:
                            outs.append(_FakeRequestOutput([_FakeCompletion('{"authors": [', [1] * 12, "stop")], [1]))
                        elif "TRUNCATED" in p:
                            outs.append(_FakeRequestOutput([_FakeCompletion(VALID_CITATION_JSON, [1] * 384, "length")], [1]))
                        else:
                            outs.append(_FakeRequestOutput([_FakeCompletion(VALID_CITATION_JSON, [1] * 40, "stop")], [1]))
                    else:
                        outs.append(_FakeRequestOutput([_FakeCompletion(VALID_CITATION_JSON, [1] * 55, "stop")], [1]))
                return outs

        eng = OfflineVLLMEngine(
            default_citation_config(),
            gpus=h200,
            llm_cls=_TwoPassLLM,
            sampling_params_cls=_FakeSamplingParams,
            structured_outputs_cls=_FakeStructuredOutputsParams,
        )
        prompts = [
            "short VALID",
            "medium length prompt with BAD_JSON marker inside",
            "very long prompt with TRUNCATED marker to verify longest-first length sorting",
        ]
        results = eng.generate_with_retry(prompts, task="citation")
        self.assertEqual(len(calls), 2)

        # Pass 1 ran longest-first without guided decoding.
        pass1_prompts, pass1_sp = calls[0]
        self.assertIsNone(pass1_sp.structured_outputs)
        self.assertEqual(pass1_sp.max_tokens, 384)
        self.assertEqual([len(p) for p in pass1_prompts], sorted((len(p) for p in prompts), reverse=True))

        # Pass 2 retried ONLY the 2 failing prompts with guided JSON and retry_max_tokens=512.
        pass2_prompts, pass2_sp = calls[1]
        self.assertIsNotNone(pass2_sp.structured_outputs)
        self.assertEqual(pass2_sp.max_tokens, 512)
        self.assertEqual(len(pass2_prompts), 2)

        # Original order restored and retried_guided flags accurate.
        self.assertEqual([r.retried_guided for r in results], [False, True, True])
        for res in results:
            self.assertEqual(res.text, VALID_CITATION_JSON)
        eng.close()

    def test_needs_guided_retry_stop_at_ceiling_and_pass2_non_destructive_retention(self) -> None:
        exact_stop = GenerationOutput(
            text=VALID_CITATION_JSON,
            output_tokens=384,
            finish_reason="stop",
        )
        self.assertFalse(needs_guided_retry(exact_stop, task="citation", first_pass_max_tokens=384))

        hit_length = GenerationOutput(
            text=VALID_CITATION_JSON,
            output_tokens=384,
            finish_reason="length",
        )
        self.assertTrue(needs_guided_retry(hit_length, task="citation", first_pass_max_tokens=384))

        unknown_reason = GenerationOutput(
            text=VALID_CITATION_JSON,
            output_tokens=384,
            finish_reason="",
        )
        self.assertTrue(needs_guided_retry(unknown_reason, task="citation", first_pass_max_tokens=384))

        # When Pass 1 decoded a dict (extra key) and Pass 2 truncates into invalid JSON, retain Pass 1.
        pass1_extra = json.dumps(dict(json.loads(VALID_CITATION_JSON), extra_note="ok"))

        class _Pass2BreaksLLM:
            def __init__(self, model: str, **kwargs: Any) -> None:
                self.model = model

            def generate(self, prompts: list[str], sp: _FakeSamplingParams) -> list[Any]:
                if sp.structured_outputs is None:
                    return [_FakeRequestOutput([_FakeCompletion(pass1_extra, [1] * 20, "stop")], [1])]
                return [_FakeRequestOutput([_FakeCompletion('{"authors": [', [1] * 512, "length")], [1])]

        eng = OfflineVLLMEngine(
            default_citation_config(),
            gpus=[GPUInfo(0, "NVIDIA H200", 141_000, (9, 0))],
            llm_cls=_Pass2BreaksLLM,
            sampling_params_cls=_FakeSamplingParams,
            structured_outputs_cls=_FakeStructuredOutputsParams,
        )
        out = eng.generate_with_retry(["prompt 1"], task="citation")
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0].retried_guided)
        self.assertEqual(out[0].text, pass1_extra)
        eng.close()

    def test_data_parallel_engine_shards_and_restores_order(self) -> None:
        worker_batches: list[list[str]] = []

        def _factory(model: str, **kwargs: Any) -> Any:
            class _WorkerLLM:
                def generate(self, prompts: list[str], sp: Any) -> list[Any]:
                    worker_batches.append(list(prompts))
                    outs = []
                    for p in prompts:
                        payload = json.loads(VALID_CITATION_JSON)
                        payload["article_title"] = p
                        outs.append(_FakeRequestOutput([_FakeCompletion(json.dumps(payload), [1] * 10)], [1]))
                    return outs

            return _WorkerLLM()

        dp = DataParallelOfflineEngine(
            default_citation_config(),
            gpu_ids=[0, 1],
            gpus=[
                GPUInfo(0, "H200", 141_000, (9, 0)),
                GPUInfo(1, "H200", 141_000, (9, 0)),
            ],
            llm_factory=_factory,
            sampling_params_cls=_FakeSamplingParams,
        )
        prompts = [f"cit_{i}_" + ("x" * (i * 5)) for i in range(6)]
        outs = dp.generate_with_retry(prompts, task="citation")
        self.assertEqual(dp.num_workers, 2)
        self.assertEqual(len(worker_batches), 2)
        self.assertEqual(len(worker_batches[0]), 3)
        self.assertEqual(len(worker_batches[1]), 3)
        self.assertEqual([json.loads(o.text)["article_title"] for o in outs], prompts)
        dp.close()

        # Verify phys_id matches GPUInfo.index rather than positional offset 0..K-1.
        mixed_gpus = [
            GPUInfo(0, "NVIDIA A100", 81_920, (8, 0)),
            GPUInfo(1, "NVIDIA A100", 81_920, (8, 0)),
            GPUInfo(4, "NVIDIA H200", 141_000, (9, 0)),
            GPUInfo(5, "NVIDIA H200", 141_000, (9, 0)),
        ]
        dp_phys = DataParallelOfflineEngine(
            default_citation_config(),
            gpu_ids=[4, 5],
            gpus=mixed_gpus,
            llm_factory=_factory,
            sampling_params_cls=_FakeSamplingParams,
        )
        self.assertEqual([m["precision_actual"] for m in dp_phys.worker_metadata], ["fp8", "fp8"])
        self.assertEqual(
            [m["used_engine_kwargs"]["max_num_seqs"] for m in dp_phys.worker_metadata],
            [1024, 1024],
        )
        dp_phys.close()

    def test_dp_engine_handles_worker_crash_and_init_error_without_deadlock(self) -> None:
        cfg = default_citation_config()
        two_gpus = [
            GPUInfo(0, "NVIDIA H200", 141_000, (9, 0)),
            GPUInfo(1, "NVIDIA H200", 141_000, (9, 0)),
        ]

        t0 = time.monotonic()
        with self.assertRaises(RuntimeError) as ctx_crash_init:
            DataParallelOfflineEngine(
                cfg,
                gpu_ids=[0, 1],
                gpus=two_gpus,
                worker_target=_spawn_worker_crash_on_init,
                init_timeout_s=10.0,
                poll_interval_s=0.05,
            )
        self.assertLess(time.monotonic() - t0, 15.0)
        self.assertIn("exited unexpectedly", str(ctx_crash_init.exception))

        t1 = time.monotonic()
        with self.assertRaises(RuntimeError) as ctx_err_init:
            DataParallelOfflineEngine(
                cfg,
                gpu_ids=[0, 1],
                gpus=two_gpus,
                worker_target=_spawn_worker_init_error,
                init_timeout_s=10.0,
                poll_interval_s=0.05,
            )
        self.assertLess(time.monotonic() - t1, 15.0)
        self.assertIn("simulated init error", str(ctx_err_init.exception))

        dp = DataParallelOfflineEngine(
            cfg,
            gpu_ids=[0, 1],
            gpus=two_gpus,
            worker_target=_spawn_worker_crash_on_batch,
            init_timeout_s=10.0,
            poll_interval_s=0.05,
        )
        t2 = time.monotonic()
        with self.assertRaises(RuntimeError) as ctx_batch:
            dp.generate_with_retry(["prompt A longer", "prompt B"], task="citation")
        self.assertLess(time.monotonic() - t2, 15.0)
        self.assertIn("exited unexpectedly", str(ctx_batch.exception))
        # Coordinator must have closed all workers and queues after the crash.
        self.assertEqual(dp._processes, [])
        self.assertEqual(dp._req_queues, [])
        self.assertEqual(dp._resp_queues, [])


class TestServerCommandAndHTTPClient(unittest.TestCase):
    def test_build_vllm_serve_command_fp8_and_bf16(self) -> None:
        h200 = [GPUInfo(0, "NVIDIA H200", 141_000, (9, 0))]
        cmd_fp8 = build_vllm_serve_command(
            default_citation_config(),
            port=8101,
            host="0.0.0.0",
            gpu_ids=[0, 1],
            gpus=h200,
        )
        self.assertEqual(cmd_fp8[:3], ["vllm", "serve", "cometadata/citation-parsing-qwen3-4b-multilingual"])
        self.assertIn("--quantization", cmd_fp8)
        self.assertEqual(cmd_fp8[cmd_fp8.index("--quantization") + 1], "fp8")
        self.assertEqual(cmd_fp8[cmd_fp8.index("--kv-cache-dtype") + 1], "fp8")
        self.assertIn("--enable-prefix-caching", cmd_fp8)
        self.assertIn("--enable-chunked-prefill", cmd_fp8)
        self.assertEqual(cmd_fp8[cmd_fp8.index("--data-parallel-size") + 1], "2")

        a100 = [GPUInfo(0, "NVIDIA A100-SXM4-80GB", 81_920, (8, 0))]
        cmd_bf16 = build_vllm_serve_command(
            default_segmentation_config(),
            port=8100,
            gpus=a100,
        )
        self.assertNotIn("--quantization", cmd_bf16)
        self.assertEqual(cmd_bf16[cmd_bf16.index("--kv-cache-dtype") + 1], "auto")
        self.assertEqual(cmd_bf16[cmd_bf16.index("--max-model-len") + 1], "16384")

        # When gpus=None, build_vllm_serve_command detects local GPUs automatically.
        with patch("citation_reference_inference.server.detect_gpus", return_value=h200) as mock_det:
            cmd_auto_h200 = build_vllm_serve_command(default_citation_config(), port=8101)
            mock_det.assert_called_once()
            self.assertIn("--quantization", cmd_auto_h200)
            self.assertEqual(cmd_auto_h200[cmd_auto_h200.index("--max-num-seqs") + 1], "1024")

        # On A100 with precision='fp8', gpus=None falls back cleanly to BF16 without --quantization.
        with patch("citation_reference_inference.server.detect_gpus", return_value=a100):
            cmd_a100_fp8 = build_vllm_serve_command(
                default_citation_config().with_overrides(precision="fp8"),
                port=8101,
            )
            self.assertNotIn("--quantization", cmd_a100_fp8)
            self.assertEqual(cmd_a100_fp8[cmd_a100_fp8.index("--kv-cache-dtype") + 1], "auto")

        # Explicit gpus=[] remains deterministic without calling detect_gpus.
        with patch("citation_reference_inference.server.detect_gpus", return_value=h200) as mock_det_empty:
            cmd_empty = build_vllm_serve_command(default_citation_config(), gpus=[])
            mock_det_empty.assert_not_called()
            self.assertNotIn("--quantization", cmd_empty)

        # Explicit kv_cache_dtype='fp8' is honored on native FP8 GPUs even in BF16 weight mode.
        cmd_bf16_fp8kv = build_vllm_serve_command(
            default_citation_config().with_overrides(precision="bf16", kv_cache_dtype="fp8"),
            gpus=h200,
        )
        self.assertNotIn("--quantization", cmd_bf16_fp8kv)
        self.assertEqual(cmd_bf16_fp8kv[cmd_bf16_fp8kv.index("--kv-cache-dtype") + 1], "fp8")

    def test_openai_vllm_client_transport_retry_length_sort_and_fast_fail(self) -> None:
        self.assertEqual(_normalize_completions_url("http://127.0.0.1:8000"), "http://127.0.0.1:8000/v1/chat/completions")
        self.assertEqual(_normalize_completions_url("http://127.0.0.1:8000/v1/"), "http://127.0.0.1:8000/v1/chat/completions")
        self.assertEqual(
            _normalize_completions_url("http://127.0.0.1:8000/v1/chat/completions"),
            "http://127.0.0.1:8000/v1/chat/completions",
        )

        recorded_calls: list[tuple[str, dict[str, str], dict[str, Any]]] = []
        lock = threading.Lock()
        transient_seen: dict[str, int] = {"count": 0}

        def _mock_transport(
            url: str,
            headers: dict[str, str],
            payload: dict[str, Any],
            _timeout_s: float,
        ) -> dict[str, Any]:
            with lock:
                recorded_calls.append((url, dict(headers), dict(payload)))
            user_msg = payload["messages"][-1]["content"]
            has_schema = "response_format" in payload
            if "TRANSIENT_429" in user_msg:
                with lock:
                    transient_seen["count"] += 1
                    attempt_num = transient_seen["count"]
                if attempt_num == 1:
                    raise RuntimeError("HTTP 429: rate limited")
            if "NEEDS_RETRY" in user_msg and not has_schema:
                content = '{"authors": [{"surname": "Broken"'
                finish = "length"
                comp_tokens = 384
            elif "PASS2_BREAKS" in user_msg:
                if not has_schema:
                    content = json.dumps(dict(json.loads(VALID_CITATION_JSON), extra="keep_me"))
                    finish = "stop"
                    comp_tokens = 40
                else:
                    content = '{"authors": ['
                    finish = "length"
                    comp_tokens = 512
            else:
                obj = json.loads(VALID_CITATION_JSON)
                obj["article_title"] = user_msg
                content = json.dumps(obj)
                finish = "stop"
                comp_tokens = 48
            return {
                "id": "chatcmpl-inmem",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": finish,
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": comp_tokens},
            }

        client = OpenAIVLLMClient(
            "http://127.0.0.1:8101",
            "cometadata/citation-parsing-qwen3-4b-multilingual",
            api_key="test-token",
            max_concurrency=4,
            max_retries=2,
            backoff_base_s=0.001,
            transport=_mock_transport,
        )
        items = [
            ("SYS", "short item"),
            ("SYS", "medium item NEEDS_RETRY"),
            ("SYS", "longer item TRANSIENT_429 with extra text for length sorting check"),
            ("SYS", "PASS2_BREAKS item"),
        ]
        outputs = client.generate_batch_with_retry(
            items,
            task="citation",
            first_pass_max_tokens=384,
            retry_max_tokens=512,
            selective_guided_retry=True,
            length_sort=True,
        )
        client.close()

        self.assertEqual(len(outputs), 4)
        self.assertFalse(outputs[0].retried_guided)
        self.assertEqual(json.loads(outputs[0].text)["article_title"], "short item")
        self.assertTrue(outputs[1].retried_guided)
        self.assertEqual(json.loads(outputs[1].text)["article_title"], "medium item NEEDS_RETRY")
        self.assertFalse(outputs[2].retried_guided)
        self.assertIn("TRANSIENT_429", json.loads(outputs[2].text)["article_title"])
        # Pass-2 broken output must not overwrite parseable Pass-1 dict.
        self.assertTrue(outputs[3].retried_guided)
        self.assertEqual(json.loads(outputs[3].text)["extra"], "keep_me")

        for url, headers, payload in recorded_calls:
            self.assertEqual(url, "http://127.0.0.1:8101/v1/chat/completions")
            self.assertEqual(headers["Authorization"], "Bearer test-token")
            self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})

        guided_reqs = [p for _u, _h, p in recorded_calls if "response_format" in p]
        self.assertEqual(len(guided_reqs), 2)
        self.assertEqual(guided_reqs[0]["response_format"]["type"], "json_schema")
        self.assertEqual(guided_reqs[0]["max_tokens"], 512)

        # 4xx (non-429/408) and PermissionError must fail fast without retrying.
        bad_400_calls = 0

        def _err_400(_u: str, _h: dict[str, str], _p: dict[str, Any], _t: float) -> dict[str, Any]:
            nonlocal bad_400_calls
            bad_400_calls += 1
            raise RuntimeError("HTTP 400: bad request")

        c400 = OpenAIVLLMClient("http://127.0.0.1:8101", "m", max_retries=3, backoff_base_s=1.0, transport=_err_400)
        with self.assertRaises(RuntimeError):
            c400.chat_completion("SYS", "x", max_tokens=16)
        self.assertEqual(bad_400_calls, 1)

        perm_calls = 0

        def _err_perm(_u: str, _h: dict[str, str], _p: dict[str, Any], _t: float) -> dict[str, Any]:
            nonlocal perm_calls
            perm_calls += 1
            raise urllib.error.URLError(PermissionError(1, "Operation not permitted"))

        cperm = OpenAIVLLMClient("http://127.0.0.1:8101", "m", max_retries=3, backoff_base_s=5.0, transport=_err_perm)
        t_perm = time.monotonic()
        with self.assertRaises(urllib.error.URLError):
            cperm.chat_completion("SYS", "x", max_tokens=16)
        self.assertEqual(perm_calls, 1)
        self.assertLess(time.monotonic() - t_perm, 0.5)

        t_wait = time.monotonic()
        with patch(
            "citation_reference_inference.server.urllib.request.urlopen",
            side_effect=urllib.error.URLError(PermissionError(1, "Operation not permitted")),
        ):
            with self.assertRaises(PermissionError):
                wait_for_server("http://127.0.0.1:9999/health", timeout_s=5.0, poll_interval_s=0.5)
        self.assertLess(time.monotonic() - t_wait, 0.5)

    def test_openai_vllm_client_http_roundtrip_and_guided_retry(self) -> None:
        if not _can_connect_loopback():
            # Live TCP loopback is blocked in no-network sandboxes; in-memory transport test above covers full protocol.
            return

        recorded_payloads: list[dict[str, Any]] = []

        class _MockOpenAIHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/health":
                    body = b'{"status":"ok"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                payload = json.loads(raw)
                recorded_payloads.append(payload)

                user_msg = payload["messages"][-1]["content"]
                has_schema = "response_format" in payload
                if "NEEDS_RETRY" in user_msg and not has_schema:
                    content = '{"authors": [{"surname": "Broken"'
                    finish = "length"
                    comp_tokens = 384
                else:
                    content = VALID_CITATION_JSON
                    finish = "stop"
                    comp_tokens = 48

                resp = {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": finish,
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": comp_tokens},
                }
                encoded = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base_url = f"http://127.0.0.1:{port}"
            wait_for_server(f"{base_url}/health", timeout_s=5.0, poll_interval_s=0.05)

            client = OpenAIVLLMClient(
                base_url,
                "cometadata/citation-parsing-qwen3-4b-multilingual",
                max_concurrency=4,
                prefer_urllib=True,
            )
            outputs = client.generate_batch_with_retry(
                [
                    ("SYS", "Normal citation 1"),
                    ("SYS", "Citation NEEDS_RETRY"),
                ],
                task="citation",
                first_pass_max_tokens=384,
                retry_max_tokens=512,
                selective_guided_retry=True,
            )
            client.close()

            self.assertEqual(len(outputs), 2)
            self.assertFalse(outputs[0].retried_guided)
            self.assertTrue(outputs[1].retried_guided)
            self.assertEqual(outputs[0].text, VALID_CITATION_JSON)
            self.assertEqual(outputs[1].text, VALID_CITATION_JSON)

            # 2 Pass-1 calls + 1 Pass-2 guided retry call = 3 total HTTP POSTs.
            self.assertEqual(len(recorded_payloads), 3)
            for req in recorded_payloads:
                self.assertEqual(req["chat_template_kwargs"], {"enable_thinking": False})

            guided_reqs = [p for p in recorded_payloads if "response_format" in p]
            self.assertEqual(len(guided_reqs), 1)
            self.assertEqual(guided_reqs[0]["response_format"]["type"], "json_schema")
            self.assertEqual(guided_reqs[0]["max_tokens"], 512)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5.0)


if __name__ == "__main__":
    unittest.main()
