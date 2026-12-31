"""CLI entrypoint for cross-encoder-rerank-calibrator."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import RerankCalibratorError, RerankCandidate, calibrate_and_filter_reranks


def _demo_payload() -> Dict[str, Any]:
    return {
        "method": "platt",
        "slope": 1.0,
        "intercept": 0.0,
        "min_signal": 0.4,
        "mmr_lambda": 0.65,
        "top_k": 2,
        "candidates": [
            {"doc_id": "p1", "text": "KV cache stability requires static tool schemas.", "raw_score": 2.9},
            {"doc_id": "p2", "text": "KV cache stability requires static tool schemas and sorted keys.", "raw_score": 2.7},
            {"doc_id": "p3", "text": "Hybrid RRF merges BM25+ and dense similarity rankings.", "raw_score": 1.6},
            {"doc_id": "p4", "text": "Cooking recipe for lemon pasta.", "raw_score": -2.1},
        ],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cross-encoder-rerank-calibrator",
        description="Calibrate raw reranker logits, filter low-signal noise, and diversify via MMR.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in calibration demo")
    parser.add_argument("--input", type=str, help="Path to JSON reranker candidates payload")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    try:
        if args.demo:
            payload = _demo_payload()
        elif args.input:
            payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
        else:
            parser.error("Provide --input <path> or --demo")
            return 2

        if not isinstance(payload, dict) or not isinstance(payload.get("candidates"), list):
            raise RerankCalibratorError("Payload must be a JSON object with a 'candidates' list")

        cands = [RerankCandidate.from_dict(item) for item in payload["candidates"]]
        report = calibrate_and_filter_reranks(
            candidates=cands,
            method=str(payload.get("method", "platt")),
            slope=float(payload.get("slope", 1.0)),
            intercept=float(payload.get("intercept", 0.0)),
            min_signal=float(payload.get("min_signal", 0.35)),
            mmr_lambda=float(payload.get("mmr_lambda", 0.7)),
            top_k=int(payload.get("top_k", 5)),
            gap_drop_ratio=float(payload.get("gap_drop_ratio", 0.0)),
        )
    except (OSError, json.JSONDecodeError, RerankCalibratorError, ValueError, TypeError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(f"kept={report.kept_count}/{report.input_count} dropped={report.dropped_count}")
        for item in report.selected:
            print(f"  #{item.final_rank} {item.doc_id} cal={item.calibrated_score:.3f} mmr={item.mmr_score:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
