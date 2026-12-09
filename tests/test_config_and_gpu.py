"""Tests for configuration dataclasses, YAML fallback parsing, and GPU auto-tuning."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from citation_reference_inference.config import (
    ExecutionConfig,
    MitigationConfig,
    PipelineConfig,
    StageConfig,
    StageModelConfig,
    list_bundled_configs,
    load_config,
    load_stage_config,
    parse_yaml_text,
)
from citation_reference_inference.gpu import (
    GPUInfo,
    detect_gpus,
    get_physical_gpu_ids,
    recommend_pipeline_gpu_split,
    recommend_vllm_kwargs,
    supports_native_fp8,
)


class TestConfigLoadingAndValidation(unittest.TestCase):
    def test_bundled_configs_present_and_parse_identically_with_fallback(self) -> None:
        bundled = list_bundled_configs()
        self.assertIn("default_pipeline", bundled)
        self.assertIn("reference_segmentation_qwen3_4b", bundled)
        self.assertIn("citation_parsing_qwen3_4b_multilingual", bundled)

        cfg_default = load_config("default_pipeline")
        cfg_fallback = load_config("default_pipeline", force_fallback_yaml=True)
        self.assertEqual(cfg_default.to_dict(), cfg_fallback.to_dict())

        self.assertEqual(cfg_default.segmentation.model_id, "cometadata/reference-segmentation-qwen3-4b")
        self.assertEqual(cfg_default.segmentation.max_model_len, 16384)
        self.assertEqual(cfg_default.segmentation.max_tokens, 1024)
        self.assertEqual(cfg_default.citation.model_id, "cometadata/citation-parsing-qwen3-4b-multilingual")
        self.assertEqual(cfg_default.citation.max_model_len, 2048)
        self.assertEqual(cfg_default.citation.first_pass_max_tokens, 384)
        self.assertEqual(cfg_default.citation.retry_max_tokens, 512)
        self.assertEqual(cfg_default.mitigations.sliding_window_overlap_blocks, 30)
        self.assertEqual(cfg_default.mitigations.sliding_window_max_tokens, 14500)
        self.assertTrue(cfg_default.mitigations.selective_guided_retry)
        self.assertFalse(cfg_default.mitigations.presplit_merged_refs)
        self.assertEqual(cfg_default.execution.pdf_chunk_size, 500)
        self.assertEqual(cfg_default.execution.shard_size, 50000)

    def test_single_stage_bundled_configs(self) -> None:
        self.assertIs(StageConfig, StageModelConfig)
        seg = load_stage_config("reference_segmentation_qwen3_4b", force_fallback_yaml=True)
        cit = load_stage_config("citation_parsing_qwen3_4b_multilingual", force_fallback_yaml=True)
        self.assertEqual(seg.stage, "segmentation")
        self.assertEqual(seg.max_model_len, 16384)
        self.assertEqual(cit.stage, "citation")
        self.assertEqual(cit.first_pass_max_tokens, 384)

    def test_fallback_yaml_parser_handles_comments_urls_lists_and_scalars(self) -> None:
        sample = """
        # Leading comment
        name: custom_run  # inline comment
        execution:
          backend: server
          seg_base_url: http://127.0.0.1:8100/v1
          parse_base_url: "http://127.0.0.1:8101"
          pdf_chunk_size: 250
          request_timeout_s: 45.5
          resume: false
          api_key: null
        tags:
          - alpha
          - beta
        inline_list: [1, 2, 3]
        inline_map: {a: true, b: 42}
        """
        parsed = parse_yaml_text(sample, force_fallback=True)
        self.assertEqual(parsed["name"], "custom_run")
        self.assertEqual(parsed["execution"]["seg_base_url"], "http://127.0.0.1:8100/v1")
        self.assertEqual(parsed["execution"]["parse_base_url"], "http://127.0.0.1:8101")
        self.assertEqual(parsed["execution"]["pdf_chunk_size"], 250)
        self.assertAlmostEqual(parsed["execution"]["request_timeout_s"], 45.5)
        self.assertFalse(parsed["execution"]["resume"])
        self.assertIsNone(parsed["execution"]["api_key"])
        self.assertEqual(parsed["tags"], ["alpha", "beta"])
        self.assertEqual(parsed["inline_list"], [1, 2, 3])
        self.assertEqual(parsed["inline_map"], {"a": True, "b": 42})

    def test_custom_yaml_file_and_with_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_path = Path(tmpdir) / "custom.yaml"
            custom_path.write_text(
                "name: custom_test\n"
                "mitigations:\n"
                "  presplit_merged_refs: true\n"
                "execution:\n"
                "  shard_size: 1000\n",
                encoding="utf-8",
            )
            cfg = load_config(custom_path, force_fallback_yaml=True)
            self.assertEqual(cfg.name, "custom_test")
            self.assertTrue(cfg.mitigations.presplit_merged_refs)
            self.assertEqual(cfg.execution.shard_size, 1000)

        updated = cfg.with_overrides(
            precision="bf16",
            backend="server",
            pdf_chunk_size=128,
            selective_guided_retry=False,
            segmentation={"max_tokens": 768},
        )
        self.assertEqual(updated.segmentation.precision, "bf16")
        self.assertEqual(updated.citation.precision, "bf16")
        self.assertEqual(updated.segmentation.max_tokens, 768)
        self.assertEqual(updated.execution.backend, "server")
        self.assertEqual(updated.execution.pdf_chunk_size, 128)
        self.assertFalse(updated.mitigations.selective_guided_retry)

        with self.assertRaises(FrozenInstanceError):
            updated.name = "mutated"  # type: ignore[misc]

    def test_config_validation_rejects_invalid_values(self) -> None:
        cfg = PipelineConfig()
        with self.assertRaises(ValueError):
            cfg.with_overrides(precision="int4")
        with self.assertRaises(ValueError):
            cfg.with_overrides(backend="unknown")
        with self.assertRaises(ValueError):
            cfg.with_overrides(nonexistent_key=123)
        with self.assertRaises(ValueError):
            MitigationConfig(sliding_window_overlap_blocks=-1)
        with self.assertRaises(ValueError):
            ExecutionConfig(shard_size=0)
        with self.assertRaises(ValueError):
            cfg.segmentation.with_overrides(temperature=float("nan"))
        with self.assertRaises(ValueError):
            cfg.segmentation.with_overrides(back_fraction=float("inf"))
        with self.assertRaises(ValueError):
            cfg.citation.with_overrides(gpu_memory_utilization=float("nan"))
        with self.assertRaises(ValueError):
            ExecutionConfig(request_timeout_s=float("nan"))
        with self.assertRaises(ValueError):
            cfg.citation.with_overrides(first_pass_max_tokens=512, retry_max_tokens=384)
        with self.assertRaises(ValueError):
            cfg.citation.with_overrides(max_model_len=512, retry_max_tokens=512)
        with self.assertRaises(ValueError):
            ExecutionConfig(resume="yes")  # type: ignore[arg-type]

    def test_fallback_yaml_indentationless_lists_and_list_of_mappings(self) -> None:
        sample = (
            "tags:\n"
            "- alpha\n"
            "- beta\n"
            "authors:\n"
            "  - surname: Smith\n"
            "    given_names: J.\n"
            "  - surname: Doe\n"
            "    given_names: A.\n"
            "flat_authors:\n"
            "- surname: van Dijken\n"
            "  given_names: B. R. J.\n"
            "next_key: ok\n"
        )
        parsed = parse_yaml_text(sample, force_fallback=True)
        self.assertEqual(parsed["tags"], ["alpha", "beta"])
        self.assertEqual(
            parsed["authors"],
            [
                {"surname": "Smith", "given_names": "J."},
                {"surname": "Doe", "given_names": "A."},
            ],
        )
        self.assertEqual(
            parsed["flat_authors"],
            [{"surname": "van Dijken", "given_names": "B. R. J."}],
        )
        self.assertEqual(parsed["next_key"], "ok")

    def test_repository_prose_and_character_hygiene(self) -> None:
        forbidden_chars = ("\u2014", "\u2013", "\u2018", "\u2019", "\u201c", "\u201d")
        banned_words = (
            "cru" + "cial",
            "piv" + "otal",
            "del" + "ve",
            "land" + "scape",
            "seam" + "less",
            "ro" + "bust",
            "leve" + "rage",
            "uti" + "lize",
            "inter" + "play",
            "tapes" + "try",
            "testa" + "ment",
            "under" + "score",
            "fos" + "tering",
            "intri" + "cate",
        )
        word_re = re.compile(r"\b(?:" + "|".join(banned_words) + r")\b", re.IGNORECASE)
        skip_parts = {".git", "__pycache__", ".venv", "venv", "build", "dist"}
        violations: list[str] = []

        for path in sorted(REPO_ROOT.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in (".py", ".md", ".yaml", ".yml"):
                continue
            rel = path.relative_to(REPO_ROOT)
            if any(part in skip_parts or part.endswith(".egg-info") for part in rel.parts):
                continue
            text = path.read_text(encoding="utf-8")
            for ch in forbidden_chars:
                if ch in text:
                    violations.append(f"{rel}: forbidden char U+{ord(ch):04X}")
            for match in word_re.finditer(text):
                violations.append(f"{rel}: banned word {match.group(0)!r}")

        self.assertEqual(violations, [], msg="\n".join(violations))


class TestGPUAutoTuning(unittest.TestCase):
    def test_supports_native_fp8_across_architectures(self) -> None:
        self.assertFalse(supports_native_fp8((7, 5)))   # Turing T4
        self.assertFalse(supports_native_fp8((8, 0)))   # Ampere A100
        self.assertFalse(supports_native_fp8((8, 6)))   # Ampere A10G / A40
        self.assertTrue(supports_native_fp8((8, 9)))    # Ada L4 / L40S
        self.assertTrue(supports_native_fp8((9, 0)))    # Hopper H100 / H200
        self.assertTrue(supports_native_fp8((10, 0)))   # Blackwell B200
        self.assertTrue(supports_native_fp8((12, 0)))   # Blackwell RTX PRO 6000

    def test_recommend_vllm_kwargs_all_vram_and_sm_tiers(self) -> None:
        h200 = [GPUInfo(index=0, name="NVIDIA H200", vram_mb=141_000, compute_capability=(9, 0))]
        a100 = [GPUInfo(index=0, name="NVIDIA A100-SXM4-80GB", vram_mb=81_920, compute_capability=(8, 0))]
        l40s = [GPUInfo(index=0, name="NVIDIA L40S", vram_mb=46_068, compute_capability=(8, 9))]
        l4 = [GPUInfo(index=0, name="NVIDIA L4", vram_mb=24_000, compute_capability=(8, 9))]
        blackwell = [GPUInfo(index=0, name="RTX PRO 6000", vram_mb=96_000, compute_capability=(12, 0))]

        h200_cit = recommend_vllm_kwargs(h200, "citation", precision="auto")
        self.assertEqual(h200_cit["quantization"], "fp8")
        self.assertEqual(h200_cit["kv_cache_dtype"], "fp8")
        self.assertEqual(h200_cit["gpu_memory_utilization"], 0.92)
        self.assertEqual(h200_cit["max_num_seqs"], 1024)
        self.assertEqual(h200_cit["max_num_batched_tokens"], 32768)
        self.assertTrue(h200_cit["enable_prefix_caching"])
        self.assertTrue(h200_cit["enable_chunked_prefill"])

        h200_seg = recommend_vllm_kwargs(h200, "segmentation", precision="auto")
        self.assertEqual(h200_seg["max_num_seqs"], 256)
        self.assertEqual(h200_seg["max_model_len"], 16384)

        h200_bf16 = recommend_vllm_kwargs(h200, "citation", precision="bf16")
        self.assertNotIn("quantization", h200_bf16)
        self.assertEqual(h200_bf16["dtype"], "bfloat16")
        self.assertEqual(h200_bf16["kv_cache_dtype"], "auto")
        self.assertEqual(h200_bf16["max_num_seqs"], 512)
        self.assertEqual(h200_bf16["max_num_batched_tokens"], 16384)

        a100_cit = recommend_vllm_kwargs(a100, "citation", precision="auto")
        self.assertNotIn("quantization", a100_cit)
        self.assertEqual(a100_cit["dtype"], "bfloat16")
        self.assertEqual(a100_cit["kv_cache_dtype"], "auto")
        self.assertEqual(a100_cit["max_num_seqs"], 512)
        self.assertEqual(a100_cit["max_num_batched_tokens"], 16384)

        l40s_cit = recommend_vllm_kwargs(l40s, "citation", precision="auto")
        self.assertEqual(l40s_cit["quantization"], "fp8")
        self.assertEqual(l40s_cit["gpu_memory_utilization"], 0.92)
        self.assertEqual(l40s_cit["max_num_seqs"], 512)
        self.assertEqual(l40s_cit["max_num_batched_tokens"], 16384)

        l40s_seg = recommend_vllm_kwargs(l40s, "segmentation", precision="auto")
        self.assertEqual(l40s_seg["max_num_seqs"], 128)

        l4_cit = recommend_vllm_kwargs(l4, "citation", precision="auto")
        self.assertEqual(l4_cit["quantization"], "fp8")
        self.assertEqual(l4_cit["gpu_memory_utilization"], 0.88)
        self.assertEqual(l4_cit["max_num_seqs"], 256)
        self.assertEqual(l4_cit["max_num_batched_tokens"], 8192)

        l4_seg = recommend_vllm_kwargs(l4, "segmentation", precision="auto")
        self.assertEqual(l4_seg["max_num_seqs"], 64)

        bw_cit = recommend_vllm_kwargs(blackwell, "citation", precision="auto")
        self.assertEqual(bw_cit["quantization"], "fp8")
        self.assertEqual(bw_cit["max_num_seqs"], 1024)

    def test_physical_gpu_ids_parsing(self) -> None:
        self.assertEqual(get_physical_gpu_ids({"CUDA_VISIBLE_DEVICES": "2,3"}), [2, 3])
        self.assertEqual(get_physical_gpu_ids({"CUDA_VISIBLE_DEVICES": ""}), [])
        self.assertEqual(get_physical_gpu_ids({"CUDA_VISIBLE_DEVICES": "-1"}), [])
        self.assertEqual(
            get_physical_gpu_ids({"CUDA_VISIBLE_DEVICES": "GPU-aaa,GPU-bbb"}),
            ["GPU-aaa", "GPU-bbb"],
        )

    def test_nvidia_smi_fallback_honors_cuda_visible_devices(self) -> None:
        smi_stdout = (
            "0, NVIDIA A100, 81920, 8.0, GPU-000\n"
            "1, NVIDIA A100, 81920, 8.0, GPU-111\n"
            "4, NVIDIA H200, 141000, 9.0, GPU-444\n"
            "5, NVIDIA H200, 141000, 9.0, GPU-555\n"
        )
        completed = subprocess.CompletedProcess(args=["nvidia-smi"], returncode=0, stdout=smi_stdout, stderr="")
        with (
            patch("citation_reference_inference.gpu._detect_gpus_via_torch", return_value=None),
            patch("citation_reference_inference.gpu.subprocess.run", return_value=completed),
        ):
            filtered = detect_gpus(env={"CUDA_VISIBLE_DEVICES": "5,4"})
            self.assertEqual([g.index for g in filtered], [5, 4])
            self.assertTrue(all(g.name == "NVIDIA H200" for g in filtered))

            by_uuid = detect_gpus(env={"CUDA_VISIBLE_DEVICES": "GPU-444"})
            self.assertEqual([g.index for g in by_uuid], [4])

            hidden = detect_gpus(env={"CUDA_VISIBLE_DEVICES": ""})
            self.assertEqual(hidden, [])

    def test_pipeline_gpu_split_ratios(self) -> None:
        self.assertEqual(recommend_pipeline_gpu_split(1), ([0], [0]))
        self.assertEqual(recommend_pipeline_gpu_split(2), ([0], [1]))
        self.assertEqual(recommend_pipeline_gpu_split(4), ([0], [1, 2, 3]))

        h200_8 = [
            GPUInfo(index=i, name="NVIDIA H200", vram_mb=141_000, compute_capability=(9, 0))
            for i in range(8)
        ]
        self.assertEqual(
            recommend_pipeline_gpu_split(8, h200_8),
            ([0, 1], [2, 3, 4, 5, 6, 7]),
        )

        l40s_8 = [
            GPUInfo(index=i, name="NVIDIA L40S", vram_mb=46_068, compute_capability=(8, 9))
            for i in range(8)
        ]
        self.assertEqual(
            recommend_pipeline_gpu_split(8, l40s_8),
            ([0, 1, 2], [3, 4, 5, 6, 7]),
        )


if __name__ == "__main__":
    unittest.main()
