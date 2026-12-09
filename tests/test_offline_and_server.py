"""Tests for offline vLLM engine fallbacks, guided-JSON retry, DP, and server HTTP client."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields as dc_fields
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import pickle
import queue
import socket
import sys
import threading
import time
import types
from typing import Any
import unittest
from unittest.mock import patch
import urllib.error

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from citation_reference_inference.config import default_citation_config, default_segmentation_config
from citation_reference_inference.gpu import GPUInfo
from citation_reference_inference import offline as offline_mod
from citation_reference_inference.offline import (
    DataParallelOfflineEngine,
    GenerationOutput,
    OfflineVLLMEngine,
    _dp_worker_loop,
    _select_retry_output,
    _shard_length_balanced,
    build_sampling_params,
    filter_vllm_engine_kwargs,
    get_cached_parse,
    needs_guided_retry,
)
from citation_reference_inference.prompts import CITATION_SYSTEM_PROMPT
from citation_reference_inference import server as server_mod
from citation_reference_inference.server import (
    OpenAIVLLMClient,
    _json_dumps_bytes,
    _json_loads_bytes,
    _normalize_completions_url,
    build_vllm_serve_command,
    launch_vllm_server,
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


def _spawn_worker_short_result(
    physical_gpu_id: Any,
    _stage_cfg: Any,
    _gpu_info: Any,
    req_q: Any,
    resp_q: Any,
) -> None:
    resp_q.put(("ready", physical_gpu_id, {"gpu": physical_gpu_id, "mode": "short"}))
    while True:
        msg = req_q.get()
        if msg is None:
            return
        if isinstance(msg, tuple) and len(msg) == 5 and msg[0] == "chat":
            _kind, batch_id, _sys_p, items, _kwargs = msg
        else:
            batch_id, items, _kwargs = msg
        short = [GenerationOutput(text=VALID_CITATION_JSON) for _ in items[:-1]]
        resp_q.put(("result", batch_id, short))


def _spawn_worker_delayed_ready_3tuple(
    physical_gpu_id: Any,
    _stage_cfg: Any,
    _gpu_info: Any,
    req_q: Any,
    resp_q: Any,
) -> None:
    time.sleep(0.15)
    resp_q.put(("ready", physical_gpu_id, {"gpu": physical_gpu_id, "mode": "3tuple"}))
    while True:
        msg = req_q.get()
        if msg is None:
            return
        if not (isinstance(msg, tuple) and len(msg) == 3):
            resp_q.put(("error", -1, f"expected 3-tuple, got len={len(msg)}"))
            return
        batch_id, prompts, _kwargs = msg
        outs = []
        for p in prompts:
            payload = json.loads(VALID_CITATION_JSON)
            payload["article_title"] = f"gpu{physical_gpu_id}:3t:{p}"
            outs.append(GenerationOutput(text=json.dumps(payload)))
        resp_q.put(("result", batch_id, outs))


def _spawn_worker_chat_5tuple(
    physical_gpu_id: Any,
    _stage_cfg: Any,
    _gpu_info: Any,
    req_q: Any,
    resp_q: Any,
) -> None:
    resp_q.put(("ready", physical_gpu_id, {"gpu": physical_gpu_id, "mode": "5tuple"}))
    while True:
        msg = req_q.get()
        if msg is None:
            return
        if isinstance(msg, tuple) and len(msg) == 5 and msg[0] == "chat":
            _kind, batch_id, sys_prompt, user_contents, _kwargs = msg
            outs = []
            for u in user_contents:
                payload = json.loads(VALID_CITATION_JSON)
                payload["article_title"] = f"gpu{physical_gpu_id}:chat:{len(sys_prompt)}:{u}"
                outs.append(GenerationOutput(text=json.dumps(payload)))
            resp_q.put(("result", batch_id, outs))
        else:
            batch_id, prompts, _kwargs = msg
            outs = []
            for p in prompts:
                payload = json.loads(VALID_CITATION_JSON)
                payload["article_title"] = f"gpu{physical_gpu_id}:raw:{p}"
                outs.append(GenerationOutput(text=json.dumps(payload)))
            resp_q.put(("result", batch_id, outs))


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

    def test_get_cached_parse_single_parse_and_pickle_strips_cache(self) -> None:
        self.assertEqual(
            [f.name for f in dc_fields(GenerationOutput)],
            ["text", "prompt_tokens", "output_tokens", "finish_reason", "retried_guided"],
        )

        parse_calls = 0
        real_parse_cit = offline_mod.parse_citation_json

        def _counting_parse_cit(raw_text: str) -> tuple[dict[str, Any] | None, bool, list[str]]:
            nonlocal parse_calls
            parse_calls += 1
            return real_parse_cit(raw_text)

        out = GenerationOutput(text=VALID_CITATION_JSON, prompt_tokens=10, output_tokens=20)
        with patch.object(offline_mod, "parse_citation_json", side_effect=_counting_parse_cit):
            self.assertFalse(needs_guided_retry(out, task="citation", first_pass_max_tokens=384))
            self.assertEqual(parse_calls, 1)
            parsed1, ok1, errs1 = get_cached_parse(out, task="citation")
            self.assertTrue(ok1)
            self.assertEqual(errs1, [])
            self.assertIsNotNone(parsed1)
            self.assertEqual(parse_calls, 1)

            # _select_retry_output reuses cached pass1 parse and caches pass2 parse.
            pass1 = GenerationOutput(
                text=json.dumps(dict(json.loads(VALID_CITATION_JSON), extra="keep")),
                output_tokens=25,
            )
            pass2 = GenerationOutput(text='{"authors": [', output_tokens=512, finish_reason="length")
            self.assertTrue(needs_guided_retry(pass1, task="citation", first_pass_max_tokens=384))
            self.assertEqual(parse_calls, 2)
            chosen = _select_retry_output(pass1, pass2, task="citation")
            self.assertIs(chosen, pass1)
            self.assertEqual(parse_calls, 3)
            _p, _ok, _e = get_cached_parse(chosen, task="citation")
            self.assertEqual(parse_calls, 3)

        # Dataclass serialization and pickling omit _parsed_cache completely.
        self.assertTrue(hasattr(out, "_parsed_cache"))
        self.assertEqual(
            set(asdict(out).keys()),
            {"text", "prompt_tokens", "output_tokens", "finish_reason", "retried_guided"},
        )
        restored = pickle.loads(pickle.dumps(out))
        self.assertFalse(hasattr(restored, "_parsed_cache"))
        self.assertEqual(restored, out)

        # Mutating text or changing num_blocks invalidates cache.
        seg_out = GenerationOutput(text='{"start": 2, "end": 8, "ref_starts": [2, 5]}')
        _sp1, ok_nb10, _e1 = get_cached_parse(seg_out, task="segmentation", num_blocks=10)
        self.assertTrue(ok_nb10)
        _sp2, ok_nb5, _e2 = get_cached_parse(seg_out, task="segmentation", num_blocks=5)
        self.assertFalse(ok_nb5)

        out.text = '{"authors": ['
        p_mut, ok_mut, _e_mut = get_cached_parse(out, task="citation")
        self.assertIsNone(p_mut)
        self.assertFalse(ok_mut)

    def test_filter_vllm_engine_kwargs_nested_compilation_config(self) -> None:
        @dataclass
        class _FakeCompilationConfig:
            max_cudagraph_capture_size: int = 512
            cudagraph_capture_sizes: list[int] | None = None

        @dataclass
        class _FakeVLLMEngineArgs:
            model: str = ""
            dtype: str = "auto"
            compilation_config: dict[str, Any] | None = None

        class _FakeRealVLLM:
            __module__ = "vllm.entrypoints.llm"

            def __init__(self, model: str, **kwargs: Any) -> None:
                self.model = model
                self.kwargs = kwargs

        fake_vllm = types.ModuleType("vllm")
        fake_vllm_config = types.ModuleType("vllm.config")
        fake_vllm_engine = types.ModuleType("vllm.engine")
        fake_vllm_arg_utils = types.ModuleType("vllm.engine.arg_utils")
        setattr(fake_vllm_config, "CompilationConfig", _FakeCompilationConfig)
        setattr(fake_vllm_arg_utils, "EngineArgs", _FakeVLLMEngineArgs)

        raw_comp = {
            "max_cudagraph_capture_size": 2048,
            "cudagraph_capture_sizes": [1, 2, 4],
            "unsupported_nested_flag": True,
        }
        with patch.dict(
            sys.modules,
            {
                "vllm": fake_vllm,
                "vllm.config": fake_vllm_config,
                "vllm.engine": fake_vllm_engine,
                "vllm.engine.arg_utils": fake_vllm_arg_utils,
            },
        ):
            filtered, dropped = filter_vllm_engine_kwargs(
                _FakeRealVLLM,
                {
                    "dtype": "bfloat16",
                    "compilation_config": raw_comp,
                    "unknown_top_flag": 1,
                },
            )

        self.assertEqual(filtered["dtype"], "bfloat16")
        self.assertEqual(
            filtered["compilation_config"],
            {"max_cudagraph_capture_size": 2048, "cudagraph_capture_sizes": [1, 2, 4]},
        )
        self.assertEqual(sorted(dropped), ["compilation_config.unsupported_nested_flag", "unknown_top_flag"])
        # Caller dict must remain untouched.
        self.assertIn("unsupported_nested_flag", raw_comp)

    def test_generate_chat_with_retry_token_length_sort_and_perf_compat_fallback(self) -> None:
        h200 = [GPUInfo(index=0, name="NVIDIA H200", vram_mb=141_000, compute_capability=(9, 0))]

        # Throughput profile falls back through perf_compat_fallback while keeping FP8 + FP8 KV.
        tp_cfg = default_citation_config().with_overrides(tuning_profile="throughput")
        perf_attempts: list[dict[str, Any]] = []

        class _RejectPerfKwargsLLM:
            def __init__(self, model: str, **kwargs: Any) -> None:
                perf_attempts.append(dict(kwargs))
                if any(
                    k in kwargs
                    for k in ("attention_backend", "compilation_config", "async_scheduling", "block_size")
                ):
                    raise RuntimeError("Older vLLM build rejected acceleration kwarg")
                self.model = model

            def generate(self, prompts: list[Any], sp: Any) -> list[Any]:
                return []

        eng_perf = OfflineVLLMEngine(
            tp_cfg,
            gpus=h200,
            llm_cls=_RejectPerfKwargsLLM,
            sampling_params_cls=_FakeSamplingParams,
        )
        self.assertEqual(len(perf_attempts), 3)
        self.assertEqual(eng_perf.init_metadata["selected_attempt"], "perf_compat_fallback")
        self.assertEqual(eng_perf.init_metadata["precision_actual"], "fp8")
        self.assertEqual(eng_perf.init_metadata["kv_cache_dtype_actual"], "fp8")
        used_perf = eng_perf.init_metadata["used_engine_kwargs"]
        for key in (
            "attention_backend",
            "compilation_config",
            "async_scheduling",
            "disable_log_stats",
            "block_size",
            "speculative_config",
        ):
            self.assertNotIn(key, used_perf)
        eng_perf.close()

        # When FP8 also fails after perf_compat_fallback, bf16_precision_fallback drops to standard BF16.
        class _RejectPerfAndFP8LLM:
            def __init__(self, model: str, **kwargs: Any) -> None:
                if kwargs.get("quantization") == "fp8":
                    raise RuntimeError("No FP8 support")
                self.model = model

            def generate(self, prompts: list[Any], sp: Any) -> list[Any]:
                return []

        eng_bf16 = OfflineVLLMEngine(
            tp_cfg,
            gpus=h200,
            llm_cls=_RejectPerfAndFP8LLM,
            sampling_params_cls=_FakeSamplingParams,
        )
        self.assertEqual(eng_bf16.init_metadata["selected_attempt"], "bf16_precision_fallback")
        self.assertEqual(eng_bf16.init_metadata["precision_actual"], "bf16")
        self.assertEqual(eng_bf16.init_metadata["used_engine_kwargs"]["max_num_seqs"], 512)
        self.assertEqual(eng_bf16.init_metadata["used_engine_kwargs"]["max_num_batched_tokens"], 16384)
        self.assertNotIn("compilation_config", eng_bf16.init_metadata["used_engine_kwargs"])
        eng_bf16.close()

        # Real-vLLM path pre-tokenizes into TokensPrompt and sorts by exact token length.
        class _HighDensityCJKTokenizer:
            """Encodes each non-ASCII char as 3 tokens and each ASCII word as 1 token."""

            def __init__(self) -> None:
                self.batch_calls = 0

            def _encode_str(self, text: str) -> list[int]:
                ids: list[int] = []
                idx = 0
                n = len(text)
                while idx < n:
                    ch = text[idx]
                    if ord(ch) > 127:
                        # 3 tokens per CJK char (high tokens-per-char ratio).
                        base = 50000 + (ord(ch) % 1000)
                        ids.extend([base, base + 1, base + 2])
                        idx += 1
                    elif ch.isalnum():
                        end = idx + 1
                        while end < n and text[end].isalnum():
                            end += 1
                        word = text[idx:end]
                        ids.append(1000 + (sum(ord(c) for c in word) % 40000))
                        idx = end
                    else:
                        ids.append(ord(ch))
                        idx += 1
                return ids

            def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
                return self._encode_str(text)

            def __call__(
                self,
                texts: list[str],
                *,
                add_special_tokens: bool = False,
                return_attention_mask: bool = False,
            ) -> dict[str, list[list[int]]]:
                self.batch_calls += 1
                return {"input_ids": [self._encode_str(t) for t in texts]}

            def apply_chat_template(
                self,
                messages: list[dict[str, str]],
                *,
                tokenize: bool = False,
                add_generation_prompt: bool = True,
                enable_thinking: bool = False,
            ) -> Any:
                rendered = (
                    f"<|im_start|>system\n{messages[0]['content']}<|im_end|>\n"
                    f"<|im_start|>user\n{messages[1]['content']}<|im_end|>\n"
                    f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
                )
                return self._encode_str(rendered) if tokenize else rendered

        tok = _HighDensityCJKTokenizer()
        recorded_batches: list[tuple[list[Any], Any]] = []
        id_to_tag: dict[tuple[int, ...], str] = {}

        class _FakeTokensPrompt(dict):
            def __init__(self, *, prompt_token_ids: list[int]) -> None:
                super().__init__(prompt_token_ids=prompt_token_ids)

        class _FakeVLLMClass:
            __module__ = "vllm.entrypoints.llm"

            def __init__(self, model: str, **kwargs: Any) -> None:
                self.model = model
                self.kwargs = kwargs

            def get_tokenizer(self) -> Any:
                return tok

            def generate(self, prompts: list[Any], sp: Any, use_tqdm: bool = False) -> list[Any]:
                recorded_batches.append((list(prompts), sp))
                outs: list[Any] = []
                for item in prompts:
                    token_ids = list(item["prompt_token_ids"])
                    tag = id_to_tag[tuple(token_ids)]
                    if sp.structured_outputs is None and tag == "retry_cjk":
                        outs.append(
                            _FakeRequestOutput([_FakeCompletion('{"authors": [', [1] * 10, "stop")], token_ids)
                        )
                    else:
                        payload = json.loads(VALID_CITATION_JSON)
                        payload["article_title"] = tag
                        outs.append(
                            _FakeRequestOutput(
                                [_FakeCompletion(json.dumps(payload), [1] * 20, "stop")],
                                token_ids,
                            )
                        )
                return outs

        fake_vllm = types.ModuleType("vllm")
        fake_vllm_inputs = types.ModuleType("vllm.inputs")
        setattr(fake_vllm, "LLM", _FakeVLLMClass)
        setattr(fake_vllm, "SamplingParams", _FakeSamplingParams)
        setattr(fake_vllm, "StructuredOutputsParams", _FakeStructuredOutputsParams)
        setattr(fake_vllm_inputs, "TokensPrompt", _FakeTokensPrompt)

        long_ascii_few_tokens = " ".join(["bibliography"] * 5)  # 64 chars, ~9 tokens
        short_cjk_many_tokens = "学术引用解析参考文献测试数据模型"  # 14 chars, 42 tokens
        retry_cjk_most_tokens = "多语言参考文献结构化解析基准测试集样本"  # 17 chars, 51 tokens
        self.assertGreater(len(long_ascii_few_tokens), len(retry_cjk_most_tokens))
        self.assertGreater(len(long_ascii_few_tokens), len(short_cjk_many_tokens))

        user_inputs = [long_ascii_few_tokens, short_cjk_many_tokens, retry_cjk_most_tokens]
        tags = ["ascii_long_chars", "cjk_many_tokens", "retry_cjk"]
        for u, tag in zip(user_inputs, tags):
            ref_ids = tok.apply_chat_template(
                [{"role": "system", "content": CITATION_SYSTEM_PROMPT}, {"role": "user", "content": u}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            id_to_tag[tuple(ref_ids)] = tag

        with patch.dict(sys.modules, {"vllm": fake_vllm, "vllm.inputs": fake_vllm_inputs}):
            eng = OfflineVLLMEngine(default_citation_config(), gpus=h200)
            # Default probe_on_init=False skips wasted dummy generate during init.
            self.assertEqual(len(recorded_batches), 0)
            results = eng.generate_chat_with_retry(
                CITATION_SYSTEM_PROMPT,
                user_inputs,
                task="citation",
            )
            batch_calls_after_first = tok.batch_calls
            # Second call reuses cached CompiledChatTemplate without re-probing.
            results_again = eng.generate_chat_with_retry(
                CITATION_SYSTEM_PROMPT,
                [short_cjk_many_tokens],
                task="citation",
            )
            eng.close()

        self.assertEqual(len(recorded_batches), 3)
        pass1_prompts, pass1_sp = recorded_batches[0]
        pass2_prompts, pass2_sp = recorded_batches[1]
        self.assertIsNone(pass1_sp.structured_outputs)
        self.assertIsNotNone(pass2_sp.structured_outputs)

        # Pass 1 received TokensPrompt instances sorted descending by exact token count,
        # placing short-char/high-token CJK strings ahead of the 64-char ASCII string.
        self.assertTrue(all(isinstance(p, _FakeTokensPrompt) for p in pass1_prompts))
        pass1_order = [id_to_tag[tuple(p["prompt_token_ids"])] for p in pass1_prompts]
        self.assertEqual(pass1_order, ["retry_cjk", "cjk_many_tokens", "ascii_long_chars"])
        pass1_tok_lens = [len(p["prompt_token_ids"]) for p in pass1_prompts]
        self.assertEqual(pass1_tok_lens, sorted(pass1_tok_lens, reverse=True))

        # Pass 2 retried only retry_cjk using the already-tokenized TokensPrompt (no extra encode batch).
        self.assertEqual(len(pass2_prompts), 1)
        self.assertIs(pass2_prompts[0], pass1_prompts[0])
        self.assertEqual(batch_calls_after_first, 2)  # 1 probe batch + 1 user batch; 0 on Pass 2.
        self.assertEqual(tok.batch_calls, 3)  # +1 user batch on second call, 0 re-probes.

        self.assertEqual([json.loads(r.text)["article_title"] for r in results], tags)
        self.assertEqual([r.retried_guided for r in results], [False, False, True])
        self.assertEqual(json.loads(results_again[0].text)["article_title"], "cjk_many_tokens")

    def test_dp_wait_ready_chat_ipc_and_shard_load_balance(self) -> None:
        # Bounded-capacity greedy min-load sharding balances total load and caps bucket count.
        self.assertEqual(_shard_length_balanced([], 2), [[], []])
        skewed = ["x" * 1000, "x" * 10, "x" * 10, "x" * 10, "x" * 10, "x" * 10]
        skew_buckets = _shard_length_balanced(skewed, 2)
        self.assertEqual(sorted(len(b) for b in skew_buckets), [3, 3])
        self.assertEqual(sorted(i for b in skew_buckets for i in b), list(range(6)))

        grad = ["x" * n for n in (100, 90, 80, 70, 60, 50)]
        grad_buckets = _shard_length_balanced(grad, 2)
        grad_loads = [sum(len(grad[i]) for i in b) for b in grad_buckets]
        self.assertEqual(sorted(len(b) for b in grad_buckets), [3, 3])
        # Greedy LPT achieves 230/220 (spread 10) vs round-robin 240/210 (spread 30).
        self.assertLessEqual(max(grad_loads) - min(grad_loads), 10)

        custom_key_buckets = _shard_length_balanced(
            [("a", 50), ("b", 40), ("c", 30), ("d", 20)],
            2,
            key_fn=lambda item: item[1],
        )
        custom_loads = [sum(w for idx in b for _k, w in [[("a", 50), ("b", 40), ("c", 30), ("d", 20)][idx]]) for b in custom_key_buckets]
        self.assertEqual(custom_loads, [70, 70])

        cfg = default_citation_config()
        two_gpus = [
            GPUInfo(0, "NVIDIA H200", 141_000, (9, 0)),
            GPUInfo(1, "NVIDIA H200", 141_000, (9, 0)),
        ]

        # force_spawn + wait_until_ready=False returns before ready; custom worker_target keeps 3-tuples.
        dp_async = DataParallelOfflineEngine(
            cfg,
            gpu_ids=[0],
            gpus=two_gpus[:1],
            worker_target=_spawn_worker_delayed_ready_3tuple,
            force_spawn=True,
            wait_until_ready=False,
            init_timeout_s=15.0,
            poll_interval_s=0.02,
        )
        try:
            self.assertEqual(dp_async.num_workers, 1)
            self.assertFalse(dp_async._ready)
            self.assertEqual(dp_async.worker_metadata, [])
            dp_async.wait_ready()
            self.assertTrue(dp_async._ready)
            self.assertEqual(len(dp_async.worker_metadata), 1)
            self.assertEqual(dp_async.worker_metadata[0]["mode"], "3tuple")
            # Idempotent second call.
            dp_async.wait_ready()
            self.assertEqual(len(dp_async.worker_metadata), 1)

            outs_3t = dp_async.generate_chat_with_retry("SYS", ["cit_a", "cit_b"], task="citation")
            self.assertEqual(len(outs_3t), 2)
            self.assertIn("gpu0:3t:<|im_start|>system\nSYS", json.loads(outs_3t[0].text)["article_title"])
            self.assertIn("cit_b", json.loads(outs_3t[1].text)["article_title"])
        finally:
            dp_async.close()

        # Auto-await wait_ready() on generate_chat_with_retry with 5-tuple chat IPC across 2 workers.
        with patch("citation_reference_inference.offline._dp_worker_loop", _spawn_worker_chat_5tuple):
            dp_chat = DataParallelOfflineEngine(
                cfg,
                gpu_ids=[0, 1],
                gpus=two_gpus,
                wait_until_ready=False,
                init_timeout_s=15.0,
                poll_interval_s=0.02,
            )
            try:
                self.assertFalse(dp_chat._ready)
                user_items = [f"item_{i}_" + ("z" * (i * 4)) for i in range(6)]
                outs_chat = dp_chat.generate_chat_with_retry("MY_SYS", user_items, task="citation")
                self.assertTrue(dp_chat._ready)
                self.assertEqual(len(dp_chat.worker_metadata), 2)
                titles = [json.loads(o.text)["article_title"] for o in outs_chat]
                for item, title in zip(user_items, titles):
                    self.assertIn(":chat:6:", title)
                    self.assertTrue(title.endswith(f":{item}"))
                gpus_used = {title.split(":")[0] for title in titles}
                self.assertEqual(gpus_used, {"gpu0", "gpu1"})
            finally:
                dp_chat.close()

        # Direct _dp_worker_loop dispatch handles both 3-tuple and 5-tuple IPC messages.
        req_q: queue.Queue[Any] = queue.Queue()
        resp_q: queue.Queue[Any] = queue.Queue()
        loop_calls: list[tuple[str, Any]] = []

        class _StubEngine:
            def __init__(self, _stage_cfg: Any, gpus: Any = None) -> None:
                self.init_metadata = {"ok": True}

            def generate_with_retry(self, prompts: list[str], **kwargs: Any) -> list[GenerationOutput]:
                loop_calls.append(("raw", list(prompts)))
                return [GenerationOutput(text=f"raw:{p}") for p in prompts]

            def generate_chat_with_retry(
                self,
                system_prompt: str,
                user_contents: list[str],
                **kwargs: Any,
            ) -> list[GenerationOutput]:
                loop_calls.append(("chat", (system_prompt, list(user_contents))))
                return [GenerationOutput(text=f"chat:{system_prompt}:{u}") for u in user_contents]

            def close(self) -> None:
                loop_calls.append(("close", None))

        req_q.put((10, ["p1"], {"task": "citation"}))
        req_q.put(("chat", 11, "S", ["u1", "u2"], {"task": "citation"}))
        req_q.put(None)
        with (
            patch.dict(os.environ, {}, clear=False),
            patch("citation_reference_inference.offline.OfflineVLLMEngine", _StubEngine),
        ):
            _dp_worker_loop(0, cfg, two_gpus[0], req_q, resp_q)

        msg_ready = resp_q.get_nowait()
        msg_raw = resp_q.get_nowait()
        msg_chat = resp_q.get_nowait()
        self.assertEqual(msg_ready[0], "ready")
        self.assertEqual((msg_raw[0], msg_raw[1], [o.text for o in msg_raw[2]]), ("result", 10, ["raw:p1"]))
        self.assertEqual(
            (msg_chat[0], msg_chat[1], [o.text for o in msg_chat[2]]),
            ("result", 11, ["chat:S:u1", "chat:S:u2"]),
        )
        self.assertEqual(loop_calls[-1], ("close", None))

    def test_perf_compat_kv_auto_fallback_and_dp_concurrent_close_and_length_mismatch(self) -> None:
        h200 = [GPUInfo(index=0, name="NVIDIA H200", vram_mb=141_000, compute_capability=(9, 0))]
        tp_cfg = default_citation_config().with_overrides(tuning_profile="throughput")
        seen_attempts: list[dict[str, Any]] = []

        class _RejectPerfAndFp8KvLLM:
            def __init__(self, model: str, **kwargs: Any) -> None:
                seen_attempts.append(dict(kwargs))
                if any(
                    k in kwargs
                    for k in ("attention_backend", "compilation_config", "async_scheduling", "block_size")
                ):
                    raise RuntimeError("Throughput acceleration kwarg unsupported")
                if kwargs.get("kv_cache_dtype") == "fp8":
                    raise RuntimeError("FP8 KV cache unsupported")
                self.model = model

            def generate(self, prompts: list[Any], sp: Any) -> list[Any]:
                return []

        eng = OfflineVLLMEngine(
            tp_cfg,
            gpus=h200,
            llm_cls=_RejectPerfAndFp8KvLLM,
            sampling_params_cls=_FakeSamplingParams,
        )
        try:
            self.assertEqual(len(seen_attempts), 4)
            self.assertEqual(eng.init_metadata["selected_attempt"], "perf_compat_kv_auto_fallback")
            self.assertEqual(eng.init_metadata["precision_actual"], "fp8")
            self.assertEqual(eng.init_metadata["kv_cache_dtype_actual"], "auto")
            self.assertEqual(
                [fb["attempt"] for fb in eng.init_metadata["fallbacks"]],
                ["primary", "kv_cache_auto_fallback", "perf_compat_fallback"],
            )
            used = eng.init_metadata["used_engine_kwargs"]
            self.assertEqual(used["quantization"], "fp8")
            self.assertEqual(used["kv_cache_dtype"], "auto")
            for key in (
                "attention_backend",
                "compilation_config",
                "async_scheduling",
                "disable_log_stats",
                "block_size",
                "speculative_config",
            ):
                self.assertNotIn(key, used)
        finally:
            eng.close()

        # Concurrent DataParallelOfflineEngine.close() across threads is thread-safe and idempotent.
        cfg = default_citation_config()
        two_gpus = [
            GPUInfo(0, "NVIDIA H200", 141_000, (9, 0)),
            GPUInfo(1, "NVIDIA H200", 141_000, (9, 0)),
        ]
        dp_close = DataParallelOfflineEngine(
            cfg,
            gpu_ids=[0, 1],
            gpus=two_gpus,
            worker_target=_spawn_worker_delayed_ready_3tuple,
            force_spawn=True,
            init_timeout_s=15.0,
            poll_interval_s=0.02,
        )
        barrier = threading.Barrier(4)
        close_errors: list[BaseException] = []

        def _close_worker() -> None:
            try:
                barrier.wait(timeout=5.0)
                dp_close.close()
            except BaseException as exc:
                close_errors.append(exc)

        threads = [threading.Thread(target=_close_worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
        self.assertEqual(close_errors, [])
        self.assertEqual(dp_close.num_workers, 0)
        dp_close.close()

        # Worker result length mismatch raises RuntimeError for both raw and chat generation.
        dp_short_raw = DataParallelOfflineEngine(
            cfg,
            gpu_ids=[0],
            gpus=two_gpus[:1],
            worker_target=_spawn_worker_short_result,
            force_spawn=True,
            init_timeout_s=15.0,
            poll_interval_s=0.02,
        )
        try:
            with self.assertRaisesRegex(RuntimeError, "output count mismatch"):
                dp_short_raw.generate_with_retry(["p1", "p2"], task="citation")
        finally:
            dp_short_raw.close()

        with patch("citation_reference_inference.offline._dp_worker_loop", _spawn_worker_short_result):
            dp_short_chat = DataParallelOfflineEngine(
                cfg,
                gpu_ids=[0],
                gpus=two_gpus[:1],
                force_spawn=True,
                init_timeout_s=15.0,
                poll_interval_s=0.02,
            )
            try:
                with self.assertRaisesRegex(RuntimeError, "output count mismatch"):
                    dp_short_chat.generate_chat_with_retry("SYS", ["u1", "u2"], task="citation")
            finally:
                dp_short_chat.close()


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

    def test_build_vllm_serve_command_and_launch_throughput_flags(self) -> None:
        h200 = [GPUInfo(0, "NVIDIA H200", 141_000, (9, 0))]

        std_cmd = build_vllm_serve_command(default_citation_config(), gpus=h200)
        for flag in ("--block-size", "--async-scheduling", "--compilation-config", "--speculative-config"):
            self.assertNotIn(flag, std_cmd)

        tp_cfg = default_citation_config().with_overrides(
            tuning_profile="throughput",
            kv_cache_dtype="bf16",
            speculative_method="suffix",
            num_speculative_tokens=6,
        )
        tp_cmd = build_vllm_serve_command(tp_cfg, port=8101, gpus=h200)
        self.assertEqual(tp_cmd[tp_cmd.index("--quantization") + 1], "fp8")
        self.assertEqual(tp_cmd[tp_cmd.index("--kv-cache-dtype") + 1], "auto")
        self.assertEqual(tp_cmd[tp_cmd.index("--max-num-seqs") + 1], "2048")
        self.assertEqual(tp_cmd[tp_cmd.index("--max-num-batched-tokens") + 1], "65536")
        self.assertEqual(tp_cmd[tp_cmd.index("--block-size") + 1], "16")
        self.assertIn("--async-scheduling", tp_cmd)

        raw_comp = tp_cmd[tp_cmd.index("--compilation-config") + 1]
        self.assertNotIn(" ", raw_comp)
        comp_cfg = json.loads(raw_comp)
        self.assertEqual(comp_cfg["max_cudagraph_capture_size"], 2048)
        self.assertEqual(comp_cfg["cudagraph_capture_sizes"][-1], 2048)

        raw_spec = tp_cmd[tp_cmd.index("--speculative-config") + 1]
        self.assertNotIn(" ", raw_spec)
        self.assertEqual(json.loads(raw_spec), {"method": "suffix", "num_speculative_tokens": 6})

        no_async_cmd = build_vllm_serve_command(
            tp_cfg.with_overrides(async_scheduling=False),
            gpus=h200,
        )
        self.assertNotIn("--async-scheduling", no_async_cmd)

        captured_envs: list[dict[str, str]] = []

        def _fake_popen(cmd: list[str], **kwargs: Any) -> Any:
            captured_envs.append(dict(kwargs["env"]))
            return object()

        clean_env = {k: v for k, v in os.environ.items() if k != "VLLM_ATTENTION_BACKEND"}
        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch("citation_reference_inference.server.subprocess.Popen", side_effect=_fake_popen),
        ):
            launch_vllm_server(tp_cfg, port=8101, gpu_ids=[0], gpus=h200)
            launch_vllm_server(
                default_segmentation_config().with_overrides(tuning_profile="throughput"),
                port=8100,
                gpu_ids=[0],
                gpus=h200,
            )

        self.assertEqual(captured_envs[0].get("VLLM_ATTENTION_BACKEND"), "FLASHINFER")
        self.assertEqual(captured_envs[0].get("CUDA_VISIBLE_DEVICES"), "0")
        self.assertNotIn("VLLM_ATTENTION_BACKEND", captured_envs[1])

        # Existing VLLM_ATTENTION_BACKEND in the process environment is preserved via setdefault.
        preset_env = dict(clean_env, VLLM_ATTENTION_BACKEND="FLASH_ATTN")
        with (
            patch.dict(os.environ, preset_env, clear=True),
            patch("citation_reference_inference.server.subprocess.Popen", side_effect=_fake_popen),
        ):
            launch_vllm_server(tp_cfg, port=8101, gpus=h200)
        self.assertEqual(captured_envs[2].get("VLLM_ATTENTION_BACKEND"), "FLASH_ATTN")

    def test_openai_vllm_client_persistent_executor_headers_and_json_codec(self) -> None:
        seen_header_ids: list[int] = []

        def _transport(
            _url: str,
            headers: dict[str, str],
            payload: dict[str, Any],
            _timeout_s: float,
        ) -> dict[str, Any]:
            seen_header_ids.append(id(headers))
            user_msg = payload["messages"][-1]["content"]
            has_schema = "response_format" in payload
            if "RETRY_ME" in user_msg and not has_schema:
                content = '{"authors": ['
                finish = "length"
            else:
                content = VALID_CITATION_JSON
                finish = "stop"
            return {
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": finish,
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20},
            }

        client = OpenAIVLLMClient(
            "http://127.0.0.1:8101",
            "test-model",
            api_key="tok",
            max_concurrency=3,
            transport=_transport,
        )
        self.assertIsNone(client._executor)
        self.assertIs(client._headers(), client._req_headers)

        client.chat_completion("SYS", "single", max_tokens=64)
        self.assertIsNone(client._executor)

        out1 = client.generate_batch_with_retry(
            [("SYS", "ok"), ("SYS", "RETRY_ME")],
            task="citation",
            first_pass_max_tokens=384,
            retry_max_tokens=512,
        )
        self.assertEqual(len(out1), 2)
        self.assertTrue(out1[1].retried_guided)
        first_executor = client._executor
        self.assertIsNotNone(first_executor)
        assert first_executor is not None
        self.assertEqual(first_executor._max_workers, 3)

        out2 = client.generate_batch_with_retry(
            [("SYS", "second batch")],
            task="citation",
            first_pass_max_tokens=384,
            retry_max_tokens=512,
        )
        self.assertEqual(len(out2), 1)
        self.assertIs(client._executor, first_executor)
        self.assertEqual(set(seen_header_ids), {id(client._req_headers)})

        client.close()
        self.assertIsNone(client._executor)
        self.assertTrue(first_executor._shutdown)
        client.close()

        with self.assertRaisesRegex(RuntimeError, "OpenAIVLLMClient has been closed"):
            client._get_executor()
        self.assertIsNone(client._executor)
        with self.assertRaisesRegex(RuntimeError, "OpenAIVLLMClient has been closed"):
            client.generate_batch_with_retry(
                [("SYS", "after close")],
                task="citation",
                first_pass_max_tokens=384,
                retry_max_tokens=512,
            )
        self.assertIsNone(client._executor)
        with self.assertRaisesRegex(RuntimeError, "OpenAIVLLMClient has been closed"):
            client.chat_completion("SYS", "after close", max_tokens=64)
        self.assertIsNone(client._executor)

        # JSON codec works with stdlib fallback and recovers when orjson.loads raises ValueError.
        sample = {"a": 1, "b": ["x", True, None]}
        with patch.object(server_mod, "_orjson", None):
            encoded_std = _json_dumps_bytes(sample)
            self.assertEqual(_json_loads_bytes(encoded_std), sample)

        class _FailingOrjson:
            @staticmethod
            def dumps(_obj: Any) -> bytes:
                raise TypeError("unsupported type")

            @staticmethod
            def loads(_raw: Any) -> Any:
                raise ValueError("strict parse failed")

        with patch.object(server_mod, "_orjson", _FailingOrjson):
            encoded_fb = _json_dumps_bytes(sample)
            self.assertEqual(_json_loads_bytes(encoded_fb), sample)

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
