"""Production vLLM inference and evaluation package for scholarly references and citations."""

from __future__ import annotations

__version__ = "0.1.0"

from .config import (
    ExecutionConfig,
    MitigationConfig,
    PipelineConfig,
    StageConfig,
    StageModelConfig,
    load_config,
)
from .eval.citation_scorer import evaluate_citations
from .eval.segmentation_scorer import evaluate_segmentation
from .pipeline import (
    DocumentPipelineResult,
    ParsedCitationResult,
    SegmentationResult,
    parse_citations,
    run_pipeline,
    segment_references,
)

__all__ = [
    "__version__",
    "DocumentPipelineResult",
    "ExecutionConfig",
    "MitigationConfig",
    "ParsedCitationResult",
    "PipelineConfig",
    "SegmentationResult",
    "StageConfig",
    "StageModelConfig",
    "evaluate_citations",
    "evaluate_segmentation",
    "load_config",
    "parse_citations",
    "run_pipeline",
    "segment_references",
]
