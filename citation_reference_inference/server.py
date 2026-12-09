"""vLLM OpenAI-compatible server launcher and concurrent HTTP client with guided-JSON retry."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import errno
import json
import logging
import os
from pathlib import Path
import signal
import subprocess
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.request

from .config import StageModelConfig
from .gpu import GPUInfo, detect_gpus, recommend_vllm_kwargs
from .offline import GenerationOutput, _select_retry_output, needs_guided_retry
from .prompts import (
    CITATION_JSON_SCHEMA,
    SEGMENTATION_JSON_SCHEMA,
    length_sort_items,
    unsort_items,
)

logger = logging.getLogger(__name__)


def build_vllm_serve_command(
    model_cfg: StageModelConfig,
    *,
    port: int = 8000,
    host: str = "127.0.0.1",
    gpu_ids: Sequence[int | str] | None = None,
    data_parallel_size: int | None = None,
    gpus: Sequence[GPUInfo] | None = None,
    extra_args: Sequence[str] | None = None,
) -> list[str]:
    """Build the tuned `vllm serve` command line for a stage model config."""
    resolved_gpus = list(gpus) if gpus is not None else detect_gpus()
    tuned = recommend_vllm_kwargs(
        resolved_gpus,
        model_cfg.stage,
        precision=model_cfg.resolve_precision(),
        max_model_len=model_cfg.max_model_len,
    )
    gpu_mem = (
        model_cfg.gpu_memory_utilization
        if model_cfg.gpu_memory_utilization is not None
        else tuned["gpu_memory_utilization"]
    )
    max_seqs = (
        model_cfg.max_num_seqs if model_cfg.max_num_seqs is not None else tuned["max_num_seqs"]
    )
    max_batched = (
        model_cfg.max_num_batched_tokens
        if model_cfg.max_num_batched_tokens is not None
        else tuned["max_num_batched_tokens"]
    )

    kv_dtype = str(tuned.get("kv_cache_dtype", "auto"))
    if model_cfg.kv_cache_dtype != "auto":
        can_fp8_kv = all(g.supports_fp8 for g in resolved_gpus) if resolved_gpus else True
        if model_cfg.kv_cache_dtype == "fp8" and not can_fp8_kv:
            logger.warning(
                "Requested kv_cache_dtype=fp8 on GPUs without native FP8 support; using auto."
            )
            kv_dtype = "auto"
        else:
            kv_dtype = model_cfg.kv_cache_dtype

    cmd: list[str] = [
        "vllm",
        "serve",
        model_cfg.model_id,
        "--host",
        host,
        "--port",
        str(port),
        "--dtype",
        str(tuned["dtype"]),
        "--max-model-len",
        str(model_cfg.max_model_len),
        "--gpu-memory-utilization",
        str(gpu_mem),
        "--max-num-seqs",
        str(max_seqs),
        "--max-num-batched-tokens",
        str(max_batched),
    ]

    if tuned.get("quantization") == "fp8":
        cmd.extend(["--quantization", "fp8", "--kv-cache-dtype", kv_dtype])
    else:
        cmd.extend(["--kv-cache-dtype", kv_dtype])

    if model_cfg.enable_prefix_caching:
        cmd.append("--enable-prefix-caching")
    if model_cfg.enable_chunked_prefill:
        cmd.append("--enable-chunked-prefill")

    dp_size = data_parallel_size
    if dp_size is None and gpu_ids is not None and len(gpu_ids) > 1:
        dp_size = len(gpu_ids)
    if dp_size is not None and dp_size > 1:
        cmd.extend(["--data-parallel-size", str(dp_size)])

    if extra_args:
        cmd.extend(str(arg) for arg in extra_args)

    return cmd


def launch_vllm_server(
    model_cfg: StageModelConfig,
    *,
    port: int = 8000,
    host: str = "127.0.0.1",
    gpu_ids: Sequence[int | str] | None = None,
    data_parallel_size: int | None = None,
    gpus: Sequence[GPUInfo] | None = None,
    extra_args: Sequence[str] | None = None,
    log_path: str | Path | None = None,
) -> subprocess.Popen[Any]:
    """Spawn a background `vllm serve` process pinned to optional CUDA_VISIBLE_DEVICES."""
    cmd = build_vllm_serve_command(
        model_cfg,
        port=port,
        host=host,
        gpu_ids=gpu_ids,
        data_parallel_size=data_parallel_size,
        gpus=gpus,
        extra_args=extra_args,
    )
    env = dict(os.environ)
    if gpu_ids is not None:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpu_ids)

    stdout_target: Any = subprocess.DEVNULL
    stderr_target: Any = subprocess.STDOUT
    log_fh = None
    try:
        if log_path is not None:
            out_path = Path(log_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            log_fh = out_path.open("w", encoding="utf-8")
            stdout_target = log_fh

        return subprocess.Popen(
            cmd,
            env=env,
            stdout=stdout_target,
            stderr=stderr_target,
            start_new_session=(os.name != "nt"),
        )
    finally:
        if log_fh is not None:
            log_fh.close()


def _is_permission_error(exc: BaseException) -> bool:
    seen: set[int] = set()
    stack: list[Any] = [exc]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        if isinstance(cur, PermissionError):
            return True
        if isinstance(cur, OSError) and getattr(cur, "errno", None) in (errno.EPERM, errno.EACCES):
            return True
        for attr in ("reason", "__cause__", "__context__"):
            nxt = getattr(cur, attr, None)
            if nxt is not None:
                stack.append(nxt)
        if isinstance(cur, BaseException):
            for arg in cur.args:
                if isinstance(arg, BaseException):
                    stack.append(arg)
    return False


def wait_for_server(
    health_url: str,
    timeout_s: float = 300.0,
    poll_interval_s: float = 0.5,
    proc: Any | None = None,
) -> None:
    """Block until health_url returns HTTP 200 or raise TimeoutError / RuntimeError."""
    deadline = time.monotonic() + timeout_s
    last_error: str | None = None
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(
                f"vLLM server process exited early with code {proc.returncode} before {health_url} became ready"
            )
        try:
            req = urllib.request.Request(health_url, method="GET")
            with urllib.request.urlopen(req, timeout=min(5.0, max(0.5, timeout_s))) as resp:
                if 200 <= resp.status < 300:
                    return
                last_error = f"HTTP {resp.status}"
        except Exception as exc:
            if _is_permission_error(exc):
                if isinstance(exc, PermissionError):
                    raise
                raise PermissionError(str(exc)) from exc
            last_error = f"{type(exc).__name__}: {exc}"
        time.sleep(poll_interval_s)

    raise TimeoutError(
        f"Timed out after {timeout_s:.1f}s waiting for vLLM server at {health_url} ({last_error})"
    )


def _signal_server_process(proc: Any, sig: int) -> None:
    pid = getattr(proc, "pid", None)
    if (
        os.name != "nt"
        and hasattr(os, "killpg")
        and isinstance(pid, int)
        and not isinstance(pid, bool)
        and pid > 0
        and pid != os.getpid()
        and (not hasattr(os, "getpgrp") or pid != os.getpgrp())
    ):
        try:
            os.killpg(pid, sig)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
    if sig == getattr(signal, "SIGKILL", 9):
        proc.kill()
    else:
        proc.terminate()


def shutdown_server(proc: Any | None, timeout_s: float = 15.0) -> None:
    """Terminate a spawned vLLM server process group cleanly."""
    if proc is None:
        return
    if proc.poll() is not None:
        return
    _signal_server_process(proc, signal.SIGTERM)
    try:
        proc.wait(timeout=timeout_s)
    except Exception:
        _signal_server_process(proc, getattr(signal, "SIGKILL", signal.SIGTERM))
        try:
            proc.wait(timeout=5.0)
        except Exception:
            pass


def _normalize_completions_url(base_url: str) -> str:
    trimmed = base_url.rstrip("/")
    if trimmed.endswith("/chat/completions"):
        return trimmed
    if trimmed.endswith("/v1"):
        return f"{trimmed}/chat/completions"
    return f"{trimmed}/v1/chat/completions"


class OpenAIVLLMClient:
    """Concurrent HTTP client for vLLM's OpenAI-compatible `/v1/chat/completions` endpoint."""

    def __init__(
        self,
        base_url: str,
        model_id: str,
        *,
        api_key: str | None = None,
        max_concurrency: int = 64,
        timeout_s: float = 120.0,
        max_retries: int = 3,
        backoff_base_s: float = 0.25,
        prefer_urllib: bool = False,
        transport: Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.endpoint_url = _normalize_completions_url(base_url)
        self.model_id = model_id
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"
        self.max_concurrency = max(1, int(max_concurrency))
        self.timeout_s = float(timeout_s)
        self.max_retries = max(0, int(max_retries))
        self.backoff_base_s = float(backoff_base_s)
        self._transport = transport

        self._session: Any | None = None
        if self._transport is None and not prefer_urllib:
            try:
                import requests  # type: ignore
                from requests.adapters import HTTPAdapter  # type: ignore

                pool_size = max(16, self.max_concurrency)
                adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
                session = requests.Session()
                session.mount("http://", adapter)
                session.mount("https://", adapter)
                self._session = session
            except ImportError:
                self._session = None

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def _post_once(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._transport is not None:
            return self._transport(self.endpoint_url, self._headers(), payload, self.timeout_s)

        if self._session is not None:
            resp = self._session.post(
                self.endpoint_url,
                headers=self._headers(),
                json=payload,
                timeout=self.timeout_s,
            )
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:400]}")
            return resp.json()

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint_url,
            data=body,
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc

    def _post_with_retries(self, payload: dict[str, Any]) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return self._post_once(payload)
            except Exception as exc:
                last_exc = exc
                if _is_permission_error(exc):
                    raise
                msg = str(exc)
                is_non_retryable_4xx = (
                    msg.startswith("HTTP 4")
                    and not msg.startswith("HTTP 429")
                    and not msg.startswith("HTTP 408")
                )
                if is_non_retryable_4xx or attempt >= self.max_retries:
                    raise
                sleep_s = self.backoff_base_s * (2 ** attempt)
                time.sleep(sleep_s)
        raise RuntimeError(f"Request to {self.endpoint_url} failed: {last_exc}")

    def chat_completion(
        self,
        system_prompt: str,
        user_content: str,
        *,
        max_tokens: int,
        temperature: float = 0.0,
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "structured_output",
    ) -> GenerationOutput:
        """Send one chat completion request with Qwen3 non-thinking enabled."""
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": json_schema,
                },
            }

        data = self._post_with_retries(payload)
        choices = data.get("choices") or []
        if not choices:
            return GenerationOutput(text="", finish_reason="error")
        choice = choices[0]
        message = choice.get("message") or {}
        usage = data.get("usage") or {}
        return GenerationOutput(
            text=str(message.get("content") or ""),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            finish_reason=str(choice.get("finish_reason") or "stop"),
        )

    def generate_batch_with_retry(
        self,
        items: Sequence[tuple[str, str]],
        *,
        task: str,
        first_pass_max_tokens: int,
        retry_max_tokens: int,
        temperature: float = 0.0,
        selective_guided_retry: bool = True,
        length_sort: bool = True,
        block_counts: Sequence[int | None] | None = None,
    ) -> list[GenerationOutput]:
        """Run concurrent Pass-1 requests and selectively retry failing rows with response_format json_schema."""
        if not items:
            return []

        item_list = list(items)
        workers = min(self.max_concurrency, len(item_list))

        def _pass1(pair: tuple[str, str]) -> GenerationOutput:
            sys_prompt, user_text = pair
            return self.chat_completion(
                sys_prompt,
                user_text,
                max_tokens=first_pass_max_tokens,
                temperature=temperature,
                json_schema=None,
            )

        if length_sort and len(item_list) > 1:
            sorted_indices, inv_perm = length_sort_items(
                list(range(len(item_list))),
                key_fn=lambda i: len(item_list[i][0]) + len(item_list[i][1]),
                descending=True,
            )
            ordered_items = [item_list[i] for i in sorted_indices]
        else:
            ordered_items = item_list
            inv_perm = None

        with ThreadPoolExecutor(max_workers=workers) as pool:
            ordered_outputs = list(pool.map(_pass1, ordered_items))

        outputs = unsort_items(ordered_outputs, inv_perm) if inv_perm is not None else ordered_outputs

        if not selective_guided_retry:
            return outputs

        retry_indices = [
            idx
            for idx, out in enumerate(outputs)
            if needs_guided_retry(
                out,
                task=task,
                first_pass_max_tokens=first_pass_max_tokens,
                num_blocks=block_counts[idx] if block_counts is not None else None,
            )
        ]
        if not retry_indices:
            return outputs

        if length_sort and len(retry_indices) > 1:
            retry_indices, _ = length_sort_items(
                retry_indices,
                key_fn=lambda i: len(item_list[i][0]) + len(item_list[i][1]),
                descending=True,
            )

        schema = CITATION_JSON_SCHEMA if task == "citation" else SEGMENTATION_JSON_SCHEMA
        schema_name = "citation_jats" if task == "citation" else "reference_segmentation"

        def _pass2(orig_idx: int) -> tuple[int, GenerationOutput]:
            sys_prompt, user_text = item_list[orig_idx]
            out = self.chat_completion(
                sys_prompt,
                user_text,
                max_tokens=retry_max_tokens,
                temperature=temperature,
                json_schema=schema,
                schema_name=schema_name,
            )
            return orig_idx, out

        with ThreadPoolExecutor(max_workers=min(workers, len(retry_indices))) as pool:
            for orig_idx, retried in pool.map(_pass2, retry_indices):
                num_blocks = block_counts[orig_idx] if block_counts is not None else None
                outputs[orig_idx] = _select_retry_output(
                    outputs[orig_idx],
                    retried,
                    task=task,
                    num_blocks=num_blocks,
                )

        return outputs

    def close(self) -> None:
        if self._session is not None:
            try:
                self._session.close()
            except Exception:
                pass
            self._session = None

    def __enter__(self) -> OpenAIVLLMClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
