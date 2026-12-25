"""Physics-grounded LLM inference benchmark suite."""

from llm_bench.contract import (
    HardwareInfo,
    InferenceRecord,
    LatencyMetrics,
    MemoryMetrics,
    ModelInfo,
    QualityMetrics,
    RunConfig,
)

__all__ = [
    "HardwareInfo",
    "InferenceRecord",
    "LatencyMetrics",
    "MemoryMetrics",
    "ModelInfo",
    "QualityMetrics",
    "RunConfig",
    "__version__",
]

__version__ = "0.1.0"
