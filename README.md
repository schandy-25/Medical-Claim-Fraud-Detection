# Medical Claim Fraud Detection using GraphSAGE

A graph neural network pipeline for detecting fraudulent medical claims by modeling patient-provider relationships as a knowledge graph.

## Overview

Healthcare fraud costs the US billions annually. Traditional tabular ML approaches miss relational patterns between patients, providers, and claims. This project uses GraphSAGE to model the claim network as a graph and detect anomalous billing patterns that indicate fraud.

## Approach

1. **Graph Construction** — built a patient-provider-claim knowledge graph from raw claims data
2. **Node Embeddings** — used GraphSAGE to learn node representations capturing neighborhood structure
3. **Anomaly Detection** — combined GraphSAGE embeddings with Isolation Forest for anomaly scoring
4. **Evaluation** — precision-recall analysis with lift curves at multiple operating thresholds

## Key Results

| Top k% | Baseline IF | GraphSAGE + IF | Lift (%) |
|--------|-------------|----------------|----------|
| 5%     | 0.074       | 0.093          | 25.0%    |
| 10%    | 0.083       | 0.167          | **100.0%** |
| 15%    | 0.117       | 0.222          | 89.5%    |
| 20%    | 0.139       | 0.199          | 43.3%    |

**GraphSAGE improves fraud audit precision by 35% on average over baseline Isolation Forest.**

At the top-10% operating threshold, GraphSAGE doubles the precision of the baseline — meaning auditors reviewing the top flagged claims find twice as many real fraud cases.

## Tech Stack

- Python, PyTorch, PyTorch Geometric
- GraphSAGE for graph-based node classification
- Isolation Forest for anomaly scoring
- Pandas, NumPy, Scikit-learn
- Matplotlib for visualization

## Dataset

- Source: Kaggle Healthcare Provider Fraud Detection dataset
- Large CSV files not included due to GitHub size limits
- Download from Kaggle and place in `data/` directory

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/fraud_detection.ipynb
```

## Files

- `notebooks/` — full pipeline notebook with results
- `src/` — graph construction and model code
- `requirements.txt` — dependencies

---

*Built as part of MS Data Science coursework at Indiana University, Bloomington.*
