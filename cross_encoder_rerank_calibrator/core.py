"""Core score calibration, minimum-signal cutoff, cliff detection, and MMR diversity."""
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

WORD_RE = re.compile(r"[A-Za-z0-9_]+")


class RerankCalibratorError(ValueError):
    """Raised when reranker candidates or calibration parameters are invalid."""


@dataclass(frozen=True)
class RerankCandidate:
    """Candidate passage scored by a cross-encoder reranker."""

    doc_id: str
    text: str
    raw_score: float
    source: str = "default"
    embedding: Optional[Tuple[float, ...]] = None

    def __post_init__(self) -> None:
        if not self.doc_id or not str(self.doc_id).strip():
            raise RerankCalibratorError("doc_id must be non-empty")
        if self.embedding is not None and not isinstance(self.embedding, tuple):
            object.__setattr__(self, "embedding", tuple(float(v) for v in self.embedding))

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "RerankCandidate":
        if not isinstance(payload, dict):
            raise RerankCalibratorError("Candidate must be a JSON object")
        raw = payload.get("raw_score")
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise RerankCalibratorError(f"raw_score must be numeric for '{payload.get('doc_id')}'")
        emb = payload.get("embedding")
        emb_t = tuple(float(v) for v in emb) if isinstance(emb, list) else None
        return cls(
            doc_id=str(payload.get("doc_id", "")).strip(),
            text=str(payload.get("text", "")),
            raw_score=float(raw),
            source=str(payload.get("source", "default")),
            embedding=emb_t,
        )


@dataclass(frozen=True)
class CalibratedCandidate:
    """Post-calibration candidate with selection status and drop diagnostics."""

    doc_id: str
    raw_score: float
    calibrated_score: float
    mmr_score: float
    redundancy_penalty: float
    selected: bool
    final_rank: Optional[int]
    drop_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "raw_score": round(self.raw_score, 6),
            "calibrated_score": round(self.calibrated_score, 6),
            "mmr_score": round(self.mmr_score, 6),
            "redundancy_penalty": round(self.redundancy_penalty, 6),
            "selected": self.selected,
            "final_rank": self.final_rank,
            "drop_reason": self.drop_reason,
        }


@dataclass(frozen=True)
class CalibrationReport:
    """Summary and item-level telemetry of reranker calibration and MMR selection."""

    method: str
    min_signal: float
    mmr_lambda: float
    input_count: int
    kept_count: int
    dropped_count: int
    score_spread: float
    selected: Tuple[CalibratedCandidate, ...]
    dropped: Tuple[CalibratedCandidate, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "min_signal": self.min_signal,
            "mmr_lambda": self.mmr_lambda,
            "input_count": self.input_count,
            "kept_count": self.kept_count,
            "dropped_count": self.dropped_count,
            "score_spread": round(self.score_spread, 6),
            "selected": [c.to_dict() for c in self.selected],
            "dropped": [c.to_dict() for c in self.dropped],
        }


def platt_scale(score: float, slope: float = 1.0, intercept: float = 0.0) -> float:
    """Map raw reranker logit to calibrated [0, 1] probability using Platt sigmoid."""
    z = (slope * score) + intercept
    if z >= 0:
        exp_neg = math.exp(-z)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(z)
    return exp_pos / (1.0 + exp_pos)


def minmax_normalize(scores: Sequence[float]) -> List[float]:
    """Scale scores linearly into [0.0, 1.0]; returns 0.5 when all scores match."""
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    if math.isclose(lo, hi, rel_tol=0.0, abs_tol=1e-12):
        return [0.5 for _ in scores]
    span = hi - lo
    return [(s - lo) / span for s in scores]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        raise RerankCalibratorError("Candidate embeddings must be non-empty and equal length")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


def candidate_similarity(a: RerankCandidate, b: RerankCandidate) -> float:
    """Compute similarity in [0, 1] via embeddings when available, else token Jaccard."""
    if a.embedding is not None and b.embedding is not None:
        return _cosine(a.embedding, b.embedding)
    tokens_a = {w.lower() for w in WORD_RE.findall(a.text)}
    tokens_b = {w.lower() for w in WORD_RE.findall(b.text)}
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / float(len(tokens_a | tokens_b))


def calibrate_and_filter_reranks(
    candidates: Sequence[RerankCandidate],
    method: str = "platt",
    slope: float = 1.0,
    intercept: float = 0.0,
    min_signal: float = 0.35,
    mmr_lambda: float = 0.7,
    top_k: int = 5,
    gap_drop_ratio: float = 0.0,
) -> CalibrationReport:
    """Calibrate reranker scores, apply cutoff & cliff filters, and select diverse top-K via MMR."""
    if method not in {"platt", "minmax"}:
        raise RerankCalibratorError("method must be 'platt' or 'minmax'")
    if slope <= 0:
        raise RerankCalibratorError("slope must be > 0")
    if not (0.0 <= min_signal <= 1.0):
        raise RerankCalibratorError("min_signal must be in [0.0, 1.0]")
    if not (0.0 <= mmr_lambda <= 1.0):
        raise RerankCalibratorError("mmr_lambda must be in [0.0, 1.0]")
    if top_k < 1:
        raise RerankCalibratorError("top_k must be >= 1")
    if not (0.0 <= gap_drop_ratio < 1.0):
        raise RerankCalibratorError("gap_drop_ratio must be in [0.0, 1.0)")

    seen_ids = set()
    for c in candidates:
        if c.doc_id in seen_ids:
            raise RerankCalibratorError(f"Duplicate candidate doc_id '{c.doc_id}'")
        seen_ids.add(c.doc_id)

    if not candidates:
        return CalibrationReport(
            method=method,
            min_signal=min_signal,
            mmr_lambda=mmr_lambda,
            input_count=0,
            kept_count=0,
            dropped_count=0,
            score_spread=0.0,
            selected=(),
            dropped=(),
        )

    raw_scores = [c.raw_score for c in candidates]
    if method == "platt":
        cal_scores = [platt_scale(s, slope=slope, intercept=intercept) for s in raw_scores]
    else:
        cal_scores = minmax_normalize(raw_scores)

    scored = sorted(
        zip(candidates, cal_scores),
        key=lambda pair: (-pair[1], -pair[0].raw_score, pair[0].doc_id),
    )
    spread = scored[0][1] - scored[-1][1]

    eligible: List[Tuple[RerankCandidate, float]] = []
    dropped: List[CalibratedCandidate] = []

    # Optional cliff-drop filter: drop tail after a steep relative gap from top score.
    cliff_triggered = False
    prev_score = scored[0][1]

    for idx, (cand, cal_s) in enumerate(scored):
        if cal_s < min_signal:
            dropped.append(
                CalibratedCandidate(
                    doc_id=cand.doc_id,
                    raw_score=cand.raw_score,
                    calibrated_score=cal_s,
                    mmr_score=cal_s,
                    redundancy_penalty=0.0,
                    selected=False,
                    final_rank=None,
                    drop_reason="below_min_signal",
                )
            )
            continue

        if idx > 0 and gap_drop_ratio > 0.0 and not cliff_triggered:
            if (prev_score - cal_s) >= gap_drop_ratio * max(prev_score, 1e-9):
                cliff_triggered = True

        if cliff_triggered:
            dropped.append(
                CalibratedCandidate(
                    doc_id=cand.doc_id,
                    raw_score=cand.raw_score,
                    calibrated_score=cal_s,
                    mmr_score=cal_s,
                    redundancy_penalty=0.0,
                    selected=False,
                    final_rank=None,
                    drop_reason="relevance_cliff_drop",
                )
            )
            continue

        eligible.append((cand, cal_s))
        prev_score = cal_s

    selected_items: List[Tuple[RerankCandidate, float, float, float]] = []
    pool = list(eligible)

    while pool and len(selected_items) < top_k:
        best_idx = 0
        best_mmr = -float("inf")
        best_penalty = 0.0

        for idx, (cand, cal_s) in enumerate(pool):
            if not selected_items:
                max_sim = 0.0
            else:
                max_sim = max(candidate_similarity(cand, sel_cand) for sel_cand, _, _, _ in selected_items)
            penalty = (1.0 - mmr_lambda) * max_sim
            mmr = (mmr_lambda * cal_s) - penalty
            if mmr > best_mmr + 1e-12 or (
                math.isclose(mmr, best_mmr, abs_tol=1e-12) and cand.doc_id < pool[best_idx][0].doc_id
            ):
                best_idx = idx
                best_mmr = mmr
                best_penalty = penalty

        chosen_cand, chosen_cal = pool.pop(best_idx)
        selected_items.append((chosen_cand, chosen_cal, best_mmr, best_penalty))

    for rem_cand, rem_cal in pool:
        max_sim = max(candidate_similarity(rem_cand, sel_cand) for sel_cand, _, _, _ in selected_items) if selected_items else 0.0
        penalty = (1.0 - mmr_lambda) * max_sim
        mmr = (mmr_lambda * rem_cal) - penalty
        dropped.append(
            CalibratedCandidate(
                doc_id=rem_cand.doc_id,
                raw_score=rem_cand.raw_score,
                calibrated_score=rem_cal,
                mmr_score=mmr,
                redundancy_penalty=penalty,
                selected=False,
                final_rank=None,
                drop_reason="top_k_budget_cutoff",
            )
        )

    selected_out = tuple(
        CalibratedCandidate(
            doc_id=cand.doc_id,
            raw_score=cand.raw_score,
            calibrated_score=cal_s,
            mmr_score=mmr_s,
            redundancy_penalty=pen,
            selected=True,
            final_rank=rank,
            drop_reason=None,
        )
        for rank, (cand, cal_s, mmr_s, pen) in enumerate(selected_items, start=1)
    )

    return CalibrationReport(
        method=method,
        min_signal=min_signal,
        mmr_lambda=mmr_lambda,
        input_count=len(candidates),
        kept_count=len(selected_out),
        dropped_count=len(dropped),
        score_spread=spread,
        selected=selected_out,
        dropped=tuple(dropped),
    )
