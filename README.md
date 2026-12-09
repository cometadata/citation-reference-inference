# citation-reference-inference

Production vLLM inference and evaluation package for two fine-tuned `Qwen/Qwen3-4B` scholarly metadata models running with `enable_thinking=False`:

1. Stage 1 reference segmentation: [`cometadata/reference-segmentation-qwen3-4b`](https://huggingface.co/cometadata/reference-segmentation-qwen3-4b)
2. Stage 2 multilingual citation parsing: [`cometadata/citation-parsing-qwen3-4b-multilingual`](https://huggingface.co/cometadata/citation-parsing-qwen3-4b-multilingual)

On `sm_89+` Ada, Hopper, and Blackwell GPUs, the default `throughput` configuration runs FP8 W8A8 weights with FP8 KV cache, `block_size=16`, asynchronous V1 scheduling, stage-specific attention selection (FlashInfer cascade shared-prefix attention for Stage 2 citation parsing and FlashAttention for 16k-context Stage 1 reference segmentation), lossless `CompiledChatTemplate` BPE pre-tokenization (`TokensPrompt`), exact greedy batch deduplication, longest-first token-length sorting, and 2-pass selective guided-JSON retry. On `< sm_89` Ampere GPUs such as A100 and A10G, `recommend_vllm_kwargs` falls back to tuned BF16 automatically.

Measured production performance on Hugging Face Jobs (`benchmarks/gpu_benchmark.py`), reporting strictly unique GPU throughput (`6,548` unique rows) separately from deduplicated corpus-mix throughput (`8,192` rows with `33%` batch overlap):
- Single H200 (`sm_90`, 141 GB) with FP8 W8A8: `18.71 PDFs/s` on Stage 1; on Stage 2, `282.24 unique citations/s` at `33,220 out_tok/s` in the full repo run (`323.85 unique citations/s` after Pass-2 grammar warmup) and `474.35 citations/s` on the `8,192`-row corpus mix with `33%` batch overlap; `193.71 end-to-end refs/s` warm dual-resident and `54.44 end-to-end refs/s` cold two-phase `run_pipeline`.
- Dual H200 (`h200x2`, 2x 141 GB) with data-parallel workers and `SPLIT_GPU_PIPELINE`: `32.43 PDFs/s` on Stage 1; on Stage 2, `479.37 unique citations/s` at `56,423 out_tok/s` and `835.62 citations/s` on the `8,192`-row corpus mix; `289.19 end-to-end refs/s` warm and `74.73 refs/s` cold.
- Single RTX PRO 6000 Blackwell (`sm_120`, 96 GB) at `$2.75/hr`: `12.10 PDFs/s` on Stage 1; on Stage 2, `192.01 unique citations/s` at `22,579 out_tok/s` and `295.19 citations/s` on the `8,192`-row corpus mix (`$53.60-$82.40` per 20.7M OJS refs); `136.23 end-to-end refs/s` warm and `57.10 refs/s` cold.
- Single L4 (`sm_89`, 24 GB, 72W) at `$0.80/hr`: fits 4B FP8 weights and FP8 KV cache within 22.6 GiB VRAM (`24.90 unique citations/s`, `36.62 citations/s` on the `8,192`-row corpus mix).
- Benchmark accuracy preserved across all tested GPUs: `0.9676-0.9692` OJS Stratified, `0.9724-0.9757` OJS 20.7M Pop-Weighted, `0.9963-0.9965` PMC Unseen Journals, `0.9907` Reference Presence F1, and `0.9809-0.9828` Exact `ref_starts` Boundary F1.

## Installation

Install the core package with the CLI, PyMuPDF block extractor, OpenAI-compatible vLLM server client, Hugging Face Hub and Datasets I/O, and evaluation suite:

```bash
pip install .
```

Install with in-process offline vLLM and Transformers support:

```bash
pip install ".[offline]"
```

Install development test dependencies:

```bash
pip install ".[dev]"
```

## Command-line usage

The package registers both `citation-ref` and `citation_reference_inference` entry points. Passing a directory to `--output` writes incremental `shard_NNNNN.jsonl` files and `checkpoint.json`; passing a `.jsonl` or `.json` file path writes a single file atomically.

### Stage 1: segment references from PDFs

```bash
citation-ref segment ./pdfs/ \
  --output ./out/segmented \
  --backend offline \
  --precision auto \
  --window-max-tokens 14500 \
  --overlap-blocks 30
```

Against an existing vLLM OpenAI-compatible server:

```bash
citation-ref segment paper.pdf \
  --backend server \
  --base-url http://127.0.0.1:8000 \
  --json
```

### Stage 2: parse raw citations into JATS JSON

Parse a single string, a `.txt` / `.jsonl` / `.json` / `.parquet` file, or a Hugging Face dataset URI:

```bash
citation-ref parse "Coffey Amanda (1999) The Ethnographic Self. London: Sage." \
  --backend offline \
  --json
```

```bash
citation-ref parse hf://datasets/cometadata/multilingual-ojs-citation-parsing-eval \
  --split ojs_test \
  --column raw_citation \
  --output ./out/parsed \
  --batch-size 16384 \
  --shard-size 50000 \
  --presplit-merged
```

### Coupled end-to-end PDF pipeline

Run Stage 0 PyMuPDF block extraction, Stage 1 reference segmentation, and Stage 2 multilingual citation parsing with incremental shard checkpointing, optional Parquet mirrors, and optional Hugging Face Hub upload:

```bash
citation-ref pipeline ./pdfs/ \
  --output ./out/pipeline \
  --hf-repo your-org/ojs-parsed-citations \
  --private \
  --backend offline \
  --precision auto \
  --pdf-chunk-size 500 \
  --shard-size 50000 \
  --parquet
```

Co-locate both 4B models on a single GPU with `>= 48 GB` VRAM to avoid model reload between chunks:

```bash
citation-ref pipeline ./pdfs/ \
  --output ./out/pipeline \
  --dual-resident
```

Connect to dedicated Stage 1 and Stage 2 `vllm serve` endpoints:

```bash
citation-ref pipeline ./pdfs/ \
  --output ./out/pipeline \
  --backend server \
  --seg-base-url http://127.0.0.1:8100 \
  --parse-base-url http://127.0.0.1:8101
```

### Evaluation and benchmark verification

Verify all 6,691 ground-truth per-record scores and model-card aggregates on `cometadata/multilingual-ojs-citation-parsing-eval`:

```bash
citation-ref eval --task verify-dataset
```

Score a pre-computed predictions JSONL file against a gold split:

```bash
citation-ref eval \
  --predictions ./preds/ojs_test_preds.jsonl \
  --gold ./data/multilingual-ojs-citation-parsing-eval/data/ojs_test.jsonl \
  --output ./reports/ojs_eval.json
```

Run live GPU evaluation across citation splits and synthetic multilingual PDF segmentation:

```bash
citation-ref eval \
  --task all \
  --splits ojs_test,pmc_test,ojs_uncertain \
  --backend offline \
  --precision auto \
  --output ./reports/live_eval.json
```

## Python API

```python
from citation_reference_inference import (
    load_config,
    parse_citations,
    run_pipeline,
    segment_references,
)

cfg = load_config("default_pipeline").with_overrides(
    precision="auto",
    pdf_chunk_size=500,
    shard_size=50000,
)

# Standalone Stage 1
seg_results = segment_references("./pdfs/", config=cfg, output_dir="./out/seg")

# Standalone Stage 2
cit_results = parse_citations(
    [
        "Mwega, F.M. (2014), A Note On Term Structure And Inflationary Expectations In Kenya.",
        "Coffey Amanda (1999) The Ethnographic Self. London: Sage.",
    ],
    config=cfg,
)

# End-to-end Stage 0 -> Stage 1 -> Stage 2
doc_results = run_pipeline("./pdfs/", config=cfg, output_dir="./out/pipeline")
for doc in doc_results:
    print(doc.doc_id, len(doc.citations))
```

## Hardware auto-tuning

`citation_reference_inference.gpu.recommend_vllm_kwargs` and `resolve_stage_vllm_kwargs` inspect compute capability and VRAM across visible GPUs and select precision, KV cache dtype, block size, CUDA graph capture ladders, stage-specific attention backend, and batching limits automatically. Bundled YAML configs enable `tuning_profile: throughput`; Python dataclass constructors keep `tuning_profile="standard"` as a conservative programmatic baseline.

| GPU tier (`throughput` profile) | Compute cap | Precision (`auto`) | KV cache | `gpu_memory_utilization` | `max_num_seqs` cit / seg | `max_num_batched_tokens` | Measured throughput & cost |
|---|---|---|---:|---:|---:|---:|---|
| H200 141GB / RTX PRO 6000 96GB, `>= 90 GB` | `sm_90` / `sm_120` | FP8 W8A8 | `fp8` | `0.92` | `2048` / `256` | `65536` | 1x H200: `18.71 PDFs/s` S1, `282.24` uniq (`323.85` post-warmup) / `474.35` corpus cit/s S2, `193.71 refs/s` E2E; 2x H200: `479.37` uniq / `835.62` corpus cit/s S2, `289.19 refs/s` E2E; RTX PRO 6000: `192.01` uniq / `295.19` corpus cit/s S2 (`$53.60-$82.40` / 20.7M refs at `$2.75/hr`) |
| H100 80GB, `75-89 GB` | `sm_90` | FP8 W8A8 | `fp8` | `0.92` | `1536` / `256` | `65536` | Hopper FlashInfer XQA + FA3 long-context segmentation |
| L40S 48GB, `38-74 GB` | `sm_89` | FP8 W8A8 | `fp8` | `0.92` | `1024` / `128` | `32768` | Mid-tier Ada FP8 with automatic `< 75 GB` co-resident halving at `gmu <= 0.50` |
| A100 80GB, `>= 75 GB` | `sm_80` | BF16 fallback | `auto` | `0.92` | `1024` / `256` | `32768` | Automatic `< sm_89` BF16 fallback with no FP8 hardware kernels |
| L4 24GB, `< 38 GB` | `sm_89` | FP8 W8A8 | `fp8` | `0.88` | `512` / `64` | `16384` | L4 (72W): `24.90` uniq / `36.62` corpus cit/s S2 at `$0.80/hr` within 24 GB VRAM |

`recommend_pipeline_gpu_split` and `run_pipeline` adapt execution mode to available GPUs:
- `1 GPU`: two-phase super-chunked execution (`super_chunk_docs: 2500`, overridable via `--super-chunk-docs` or `SUPER_CHUNK_DOCS`) runs Stage 1 at full `0.92` VRAM across the super-chunk with spawned multi-core Stage 0 PDF prefetching, releases Stage 1 cleanly, and streams coalesced Stage 2 batches with monotonic document checkpoint commits; or co-locates both models at `0.42` VRAM with `--dual-resident` on `>= 48 GB` GPUs.
- `2 GPUs`: `1:1` split assigning `[0]` to Stage 1 and `[1]` to Stage 2, booting both engines concurrently and overlapping Stage 0, Stage 1, and Stage 2 across chunks.
- `4 GPUs`: `1:3` split assigning `[0]` to Stage 1 and `[1, 2, 3]` to Stage 2.
- `8 GPUs` on H100/H200: `2:6` split assigning `[0, 1]` to Stage 1 and `[2, 3, 4, 5, 6, 7]` to Stage 2.
- `8 GPUs` on L40S: `3:5` split assigning `[0, 1, 2]` to Stage 1 and `[3, 4, 5, 6, 7]` to Stage 2.

If a specific vLLM build or attention backend rejects `kv_cache_dtype="fp8"`, `OfflineVLLMEngine` logs a warning and retries automatically with `kv_cache_dtype="auto"`, then falls back to calibrated BF16 when `precision="auto"`.

## Production scale mitigations

1. **30-block sliding window for `> 16k`-token PDFs.** `build_sliding_windows` slices documents exceeding `sliding_window_max_tokens`, defaulting to `14500`, into overlapping windows with `30` shared blocks while capping oversized single-block prompts. `stitch_window_segmentations` maps local window indices back to global block indices and reconciles overlap boundaries at each shared region midpoint so truncated edge fragments do not duplicate or clip references.
2. **2-pass unconstrained and selective guided-JSON retry.** `OfflineVLLMEngine` and `OpenAIVLLMClient` run Pass 1 greedily at `temperature=0.0` with `first_pass_max_tokens=384` for citations and `1024` for segmentation with zero FSM overhead. Pass 2 retries only rows that fail strict schema validation or hit the token ceiling using JSON-schema guided decoding via `StructuredOutputsParams` on vLLM `0.11+`, `GuidedDecodingParams` on vLLM `0.8-0.10`, or `response_format={"type": "json_schema", ...}` in server mode at `retry_max_tokens=512` or `1536`.
3. **Conservative merged-reference pre-splitting.** When `--presplit-merged` or `presplit_merged_refs: true` is enabled, `presplit_merged_reference` splits concatenated multi-reference strings at numbered newline, DOI/URL, inline bracket, and sequential dot-numbered boundaries while leaving single multilingual citations intact.
4. **Incremental 50k-record shard checkpointing.** `ShardCheckpointManager` writes numbered `shard_00000.jsonl` files, optional typed `.parquet` mirrors, and atomic `checkpoint.json` updates so interrupted or spot-preempted runs resume from the last completed record ID in bounded memory.

## Configuration reference

Bundled YAML profiles live in `citation_reference_inference/models/`:
- `default_pipeline.yaml`: full Stage 1, Stage 2, mitigation, and execution defaults.
- `reference_segmentation_qwen3_4b.yaml`: Stage 1 segmentation model parameters.
- `citation_parsing_qwen3_4b_multilingual.yaml`: Stage 2 citation parser model parameters.

Key fields in `default_pipeline.yaml`:

```yaml
segmentation:
  model_id: cometadata/reference-segmentation-qwen3-4b
  max_model_len: 16384
  max_tokens: 1024
  first_pass_max_tokens: 1024
  retry_max_tokens: 1536
  precision: auto
  tuning_profile: throughput
  enable_prefix_caching: true
  enable_chunked_prefill: true
  length_sort: true
  back_fraction: 0.65

citation:
  model_id: cometadata/citation-parsing-qwen3-4b-multilingual
  max_model_len: 2048
  max_tokens: 512
  first_pass_max_tokens: 384
  retry_max_tokens: 512
  precision: auto
  tuning_profile: throughput
  enable_prefix_caching: true
  enable_chunked_prefill: true
  length_sort: true

mitigations:
  sliding_window_overlap_blocks: 30
  sliding_window_max_tokens: 14500
  selective_guided_retry: true
  presplit_merged_refs: false
  skip_running_headers: true

execution:
  backend: offline
  pdf_chunk_size: 500
  shard_size: 50000
  batch_size: 16384
  dual_resident: false
  max_concurrency: 512
  super_chunk_docs: 2500
  resume: true
  write_parquet: false
```

## Evaluation

Run the full CPU-only unit test suite without requiring a GPU or `vllm`:

```bash
python3 -m unittest discover -s tests -v
pytest -v
```

`citation_reference_inference.eval.citation_scorer` embeds the exact audited JATS citation scorer matching all 6,691 ground-truth scores across `ojs_test` 485x3, `pmc_test` 774x3, and `ojs_train` 1,457x2 with 0 mismatches. Live multi-split evaluation coalesces `ojs_test`, `pmc_test`, and `ojs_uncertain` into a single Stage 2 engine pass, and runs Stage 1 and Stage 2 concurrently on multi-GPU hosts. Reproducible end-to-end GPU throughput and accuracy parity benchmarks can be executed via `python3 benchmarks/gpu_benchmark.py`.

## Hugging Face Jobs

`citation_reference_inference/hf_jobs/hf_job_runner.py` includes a PEP 723 inline script header, async-signal-safe `SIGTERM` shard flushing, and RSS memory logging for unattended batch runs on Hugging Face Jobs.

Parse a Hugging Face dataset on an L40S GPU inside the `vllm/vllm-openai:latest` container and upload sharded results:

```bash
hf jobs run \
  --flavor l40sx1 \
  --image vllm/vllm-openai:latest \
  --secrets HF_TOKEN \
  -e TASK=parse \
  -e INPUT_SOURCE=hf://datasets/cometadata/multilingual-ojs-citation-parsing-eval \
  -e OUTPUT_DIR=/tmp/out \
  -e HF_REPO_ID=your-org/ojs-citations-parsed \
  -e PRIVATE=true \
  -e BACKEND=offline \
  -e PRECISION=auto \
  -e BATCH_SIZE=4096 \
  -e SHARD_SIZE=50000 \
  -- bash -c "pip install -q git+https://github.com/cometadata/citation-reference-inference.git && python -m citation_reference_inference.hf_jobs"
```

Run the standalone PEP 723 script directly with `hf jobs uv run`:

```bash
hf jobs uv run \
  --flavor l40sx1 \
  --secrets HF_TOKEN \
  -e TASK=parse \
  -e INPUT_SOURCE=hf://datasets/cometadata/multilingual-ojs-citation-parsing-eval \
  -e OUTPUT_DIR=/tmp/out \
  -e HF_REPO_ID=your-org/ojs-citations-parsed \
  -e PRIVATE=true \
  citation_reference_inference/hf_jobs/hf_job_runner.py
```

Run live Stage 1 and Stage 2 benchmark evaluation on an H200 GPU:

```bash
hf jobs run \
  --flavor h200x1 \
  --image vllm/vllm-openai:latest \
  --secrets HF_TOKEN \
  -e TASK=eval \
  -e EVAL_TASK=all \
  -e EVAL_SPLITS=ojs_test,pmc_test,ojs_uncertain \
  -e OUTPUT_DIR=/tmp/eval_out \
  -e BACKEND=offline \
  -e PRECISION=auto \
  -- bash -c "pip install -q git+https://github.com/cometadata/citation-reference-inference.git && python -m citation_reference_inference.hf_jobs"
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
