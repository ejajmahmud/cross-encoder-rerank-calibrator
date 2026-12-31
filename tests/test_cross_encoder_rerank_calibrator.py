import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from cross_encoder_rerank_calibrator import (
    RerankCalibratorError,
    RerankCandidate,
    calibrate_and_filter_reranks,
    minmax_normalize,
    platt_scale,
)
from cross_encoder_rerank_calibrator.cli import main


class TestCrossEncoderRerankCalibrator(unittest.TestCase):
    def test_platt_and_minmax_normalization(self):
        self.assertAlmostEqual(platt_scale(0.0), 0.5, places=6)
        self.assertGreater(platt_scale(4.0), 0.95)
        self.assertEqual(minmax_normalize([10.0, 10.0]), [0.5, 0.5])
        self.assertEqual(minmax_normalize([2.0, 6.0, 10.0]), [0.0, 0.5, 1.0])

    def test_min_signal_drops_all_irrelevant_candidates(self):
        cands = [
            RerankCandidate("n1", "Off topic text A", raw_score=-3.0),
            RerankCandidate("n2", "Off topic text B", raw_score=-1.5),
        ]
        report = calibrate_and_filter_reranks(cands, method="platt", min_signal=0.4)
        self.assertEqual(report.kept_count, 0)
        self.assertEqual(report.dropped_count, 2)
        self.assertTrue(all(d.drop_reason == "below_min_signal" for d in report.dropped))

    def test_mmr_diversity_promotes_novel_passage_over_duplicate(self):
        cands = [
            RerankCandidate("d1", "alpha beta gamma delta epsilon", raw_score=2.8),
            RerankCandidate("d1_dup", "alpha beta gamma delta epsilon zeta", raw_score=2.75),
            RerankCandidate("d2", "completely distinct architecture vector search", raw_score=2.2),
        ]
        report = calibrate_and_filter_reranks(cands, method="platt", min_signal=0.3, mmr_lambda=0.55, top_k=2)
        selected_ids = [s.doc_id for s in report.selected]
        self.assertEqual(selected_ids, ["d1", "d2"])
        self.assertEqual(report.dropped[0].drop_reason, "top_k_budget_cutoff")

    def test_gap_cliff_drop_filters_low_tail(self):
        cands = [
            RerankCandidate("top", "exact match", raw_score=4.0),
            RerankCandidate("tail1", "weak match", raw_score=0.0),
            RerankCandidate("tail2", "weak match two", raw_score=-0.1),
        ]
        report = calibrate_and_filter_reranks(cands, method="platt", min_signal=0.2, gap_drop_ratio=0.35, top_k=3)
        self.assertEqual([c.doc_id for c in report.selected], ["top"])
        self.assertEqual({d.drop_reason for d in report.dropped}, {"relevance_cliff_drop"})

    def test_validation_errors(self):
        with self.assertRaises(RerankCalibratorError):
            calibrate_and_filter_reranks([RerankCandidate("a", "x", 1.0)], method="unknown")
        with self.assertRaises(RerankCalibratorError):
            calibrate_and_filter_reranks(
                [RerankCandidate("a", "x", 1.0), RerankCandidate("a", "y", 2.0)]
            )

    def test_cli_demo_and_input_file(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo", "--json"])
        self.assertEqual(rc, 0)
        demo = json.loads(buf.getvalue())
        self.assertEqual([c["doc_id"] for c in demo["selected"]], ["p1", "p3"])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "rerank.json"
            p.write_text(
                json.dumps(
                    {
                        "method": "minmax",
                        "min_signal": 0.4,
                        "top_k": 1,
                        "candidates": [
                            {"doc_id": "k1", "text": "high relevance", "raw_score": 10.0},
                            {"doc_id": "k2", "text": "low relevance", "raw_score": 1.0},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            out = io.StringIO()
            with redirect_stdout(out):
                rc2 = main(["--input", str(p), "--json"])
            self.assertEqual(rc2, 0)
            parsed = json.loads(out.getvalue())
            self.assertEqual(parsed["selected"][0]["doc_id"], "k1")
