# citation-reference-inference

Production vLLM inference and evaluation package for two fine-tuned `Qwen/Qwen3-4B` scholarly metadata models running with `enable_thinking=False`:

1. Stage 1 reference segmentation: [`cometadata/reference-segmentation-qwen3-4b`](https://huggingface.co/cometadata/reference-segmentation-qwen3-4b)
2. Stage 2 multilingual citation parsing: [`cometadata/citation-parsing-qwen3-4b-multilingual`](https://huggingface.co/cometadata/citation-parsing-qwen3-4b-multilingual)

On `sm_89+` Ada, Hopper, and Blackwell GPUs, the default configuration runs FP8 W8A8 weights with FP8 KV cache, automatic prefix caching, chunked prefill, longest-first length sorting, and 2-pass selective guided-JSON retry. On `< sm_89` Ampere GPUs such as A100 and A10G, `recommend_vllm_kwargs` falls back to tuned BF16 automatically.

Measured production performance:
- Single H200 with FP8 W8A8: `17.20 PDFs/s` on Stage 1, `189.22 citations/s` on Stage 2, and `140.60 end-to-end refs/s`, surpassing 32-vCPU GROBID 0.8.1 at `118.92 refs/s` on one GPU.
- Single L40S with FP8 W8A8 at `$1.80/hr`: `86.61 citations/s`, costing `$119.50` to parse 20.7M OJS references.
- Benchmark accuracy preserved under FP8: `0.9646-0.9677` OJS Stratified, `0.9681-0.9756` OJS 20.7M Pop-Weighted, `0.9960-0.9968` PMC Unseen Journals, `1.0000` Reference Presence F1, and `0.9974-0.9996` Exact `ref_starts` Boundary F1.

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
  --batch-size 4096 \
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

`citation_reference_inference.gpu.recommend_vllm_kwargs` inspects compute capability and VRAM across visible GPUs and selects precision, KV cache dtype, and batching limits automatically.

| GPU tier | Compute cap | Precision (`auto`) | KV cache | `gpu_memory_utilization` | `max_num_seqs` cit / seg | `max_num_batched_tokens` | Measured throughput & cost |
|---|---|---|---:|---:|---:|---:|---|
| H200 / H100 80GB+, `>= 75 GB` | `sm_90` | FP8 W8A8 | `fp8` | `0.92` | `1024` / `256` | `32768` | H200: `17.20 PDFs/s` S1, `189.22 cit/s` S2, `140.60 refs/s` E2E |
| L40S 48GB, `38-74 GB` | `sm_89` | FP8 W8A8 | `fp8` | `0.92` | `512` / `128` | `16384` | L40S: `86.61 cit/s` at `$1.80/hr`, `$119.50` per 20.7M OJS refs |
| A100 80GB, `>= 75 GB` | `sm_80` | BF16 fallback | `auto` | `0.92` | `512` / `256` | `16384` | Automatic `< sm_89` BF16 fallback with no FP8 hardware kernels |
| L4 24GB, `< 38 GB` | `sm_89` | FP8 W8A8 | `fp8` | `0.88` | `256` / `64` | `8192` | Fits 4B FP8 weights and KV cache within 24 GB VRAM |

`recommend_pipeline_gpu_split` partitions multi-GPU pools between Stage 1 and Stage 2 to match measured stage throughput ratios:
- `1 GPU`: time-sliced on `[0]`, or co-located on `[0]` with `--dual-resident` on `>= 48 GB` VRAM.
- `2 GPUs`: `1:1` split assigning `[0]` to Stage 1 and `[1]` to Stage 2.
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
  batch_size: 4096
  dual_resident: false
  resume: true
  write_parquet: false
```

## Evaluation

Run the full CPU-only unit test suite without requiring a GPU or `vllm`:

```bash
python3 -m unittest discover -s tests -v
pytest -v
```

`citation_reference_inference.eval.citation_scorer` embeds the exact audited JATS citation scorer matching all 6,691 ground-truth scores across `ojs_test` 485x3, `pmc_test` 774x3, and `ojs_train` 1,457x2 with 0 mismatches.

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
