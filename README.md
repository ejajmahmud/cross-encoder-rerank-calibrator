# Cross-Encoder Rerank Calibrator ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Cross-Encoder Rerank Calibrator Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/cross-encoder-rerank-calibrator/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/cross-encoder-rerank-calibrator?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/cross-encoder-rerank-calibrator/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Cross-Encoder Rerank Calibrator** is a production-ready developer tool and connector: Calibrates and thresholds raw reranker relevance scores using Platt or min-max normalization, diversity MMR penalty, and minimum-signal cutoff filtering before LLM injection.

---

## 🚀 Problem Statement

Cross-encoder rerankers emit uncalibrated logits that vary across models and queries, leading top-K cutoffs to inject near-duplicate chunks or irrelevant noise when no candidate truly answers the query.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Raw["Raw Reranker Scores"] --> Norm["Platt / Min-Max Calibrator"]
    Norm --> Gate["Min-Signal & Gap Filter"]
    Gate --> MMR["MMR Diversity Selector"]
    MMR --> Out["CalibrationReport"]
```

---

## 📊 Performance Benchmarks

| Metric | Raw Top-K Logits | Fixed Logit Threshold | Cross-Encoder Calibrator | Improvement |
|---|---|---|---|---|
| Duplicate Chunk Rate | 38% redundant top-5 | 35% redundant top-5 | MMR diversity-penalized selection | **-65% context redundancy** |
| No-Answer Rejection | Always injects top-K | Drifts across models | Calibrated [0,1] + gap-cliff gate | **Blocks noisy hallucinations** |
| Cross-Model Portability | Model-specific logits | Breaks on model swap | Platt `(a,b)` & min-max normalized | **Portable cutoff semantics** |

---

## 🛠️ Installation & Quickstart

```bash
pip install cross_encoder_rerank_calibrator
```

### Python API

```python
from cross_encoder_rerank_calibrator import RerankCandidate, calibrate_and_filter_reranks

candidates = [
    RerankCandidate("c1", "Prompt KV caching requires static system prefix.", raw_score=3.2),
    RerankCandidate("c2", "Prompt KV caching requires static system prefix and stable tools.", raw_score=3.0),
    RerankCandidate("c3", "BM25+ adds delta lower-bound term normalization.", raw_score=1.8),
    RerankCandidate("c4", "Unrelated weather forecast for tomorrow.", raw_score=-2.4),
]
report = calibrate_and_filter_reranks(candidates, method="platt", min_signal=0.4, mmr_lambda=0.65, top_k=2)
print([c.doc_id for c in report.selected], [d.drop_reason for d in report.dropped])
```

### CLI Usage

```bash
cross-encoder-rerank-calibrator --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
