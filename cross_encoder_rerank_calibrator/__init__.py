"""Calibrate cross-encoder reranker logits, apply MMR diversity, and filter noise."""
from .core import (
    CalibratedCandidate,
    CalibrationReport,
    RerankCalibratorError,
    RerankCandidate,
    calibrate_and_filter_reranks,
    candidate_similarity,
    minmax_normalize,
    platt_scale,
)

__version__ = "0.1.0"
__all__ = [
    "CalibratedCandidate",
    "CalibrationReport",
    "RerankCalibratorError",
    "RerankCandidate",
    "calibrate_and_filter_reranks",
    "candidate_similarity",
    "minmax_normalize",
    "platt_scale",
]
