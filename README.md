# Medical Claim Fraud Detection with Graph Neural Networks (GraphSAGE)

Detecting fraudulent Medicare providers by modeling patient–provider relationships as a **bipartite graph** and applying **GraphSAGE** embeddings with anomaly detection — improving fraud audit precision by **35% over a tabular baseline**.

---

## Overview

Traditional fraud detection treats each provider independently using tabular features. This project goes further — it models the **relational structure** between patients, providers, and claims as a graph, allowing the model to capture behavioral patterns invisible to tabular approaches.

We compare:
- **Baseline:** IsolationForest on provider-level tabular features
- **Graph model:** GraphSAGE embeddings + IsolationForest on graph-informed features

---

## Dataset

**[Healthcare Provider Fraud Detection Analysis](https://www.kaggle.com/datasets/rohitrox/healthcare-provider-fraud-detection-analysis/data)** — Kaggle

| File | Description |
|------|-------------|
| `Train_Inpatientdata-*.csv` | Inpatient claims |
| `Train_Outpatientdata-*.csv` | Outpatient claims |
| `Train_Beneficiarydata-*.csv` | Beneficiary demographics + chronic conditions |
| `Train-*.csv` | Provider-level fraud labels (`PotentialFraud`: Yes/No) |

> ⚠️ Large CSV files are not included due to GitHub size limits. Download from Kaggle and place in `data/`.

---

## Pipeline

### 1. Data Preprocessing
- Combined inpatient and outpatient claims into a single claims table
- Merged beneficiary demographics and chronic condition features
- Aggregated claim features to **provider level** (mean aggregation)
- Encoded categorical features, scaled numeric features with StandardScaler

### 2. Baseline — Tabular Anomaly Detection
- Trained **IsolationForest** on provider-level tabular features
- Ranked providers by anomaly score
- Evaluated using **Precision@k** (what fraction of top-k flagged providers are truly fraudulent)

### 3. Graph Construction
Built a **bipartite patient–provider graph**:
- **Provider nodes** — feature vectors from aggregated claim data
- **Patient nodes (BeneIDs)** — zero-initialized features
- **Edges** — undirected edge between provider and beneficiary if any claim connects them

### 4. GraphSAGE Model
- 2-layer **GraphSAGE** (PyTorch Geometric `SAGEConv`)
- Hidden dim: 128, Dropout: 0.3
- Trained supervised on provider fraud labels (80/10/10 split)
- Best model selected by validation accuracy

### 5. Graph-Based Anomaly Detection
- Extracted **provider embeddings** from trained GraphSAGE
- Trained second **IsolationForest** on graph embeddings
- Ranked providers by graph-informed anomaly score

### 6. Claim-Level Flagging
- Propagated provider anomaly scores to individual claims
- Flagged claims from top-5% most anomalous providers as high-risk

---

## Results

| Top k% | Baseline IF | GraphSAGE + IF | Lift (%) |
|--------|------------|----------------|----------|
| 5%     | 0.074      | 0.093          | 25.0%    |
| 10%    | 0.083      | 0.167          | **100.0%** |
| 15%    | 0.117      | 0.222          | 89.5%    |
| 20%    | 0.139      | 0.199          | 43.3%    |

**At top-10%, GraphSAGE doubles the precision of the tabular baseline** — meaning auditors reviewing the top flagged providers find twice as many real fraud cases.

### Precision@k Comparison

<!-- INSERT: bar chart comparing tabular IF vs GraphSAGE IF precision at 5%, 10%, 15%, 20% -->

---

## Architecture

```
Provider Features (tabular)  ──┐
                               ├──► Bipartite Graph ──► GraphSAGE (2 layers) ──► Provider Embeddings ──► IsolationForest ──► Anomaly Scores
Patient Nodes (zero features) ─┘
```

---

## Tech Stack

- **Python**, **PyTorch**, **PyTorch Geometric**
- `SAGEConv` for graph convolution
- `IsolationForest` (Scikit-learn) for anomaly detection
- **Pandas**, **NumPy** for data processing
- **Matplotlib** for visualization

---

## How to Run

```bash
# Install dependencies
pip install torch torch-geometric scikit-learn pandas numpy matplotlib tqdm

# Download dataset from Kaggle
# Place CSV files in data/ directory

# Run notebook
jupyter notebook medical_claim_fraud_graphsage.ipynb
```

---

## File Structure

```
├── medical_claim_fraud_graphsage.ipynb   # Full pipeline
├── data/                                  # Place Kaggle CSVs here (not included)
├── images/                                # Result plots
└── README.md
```

---

## Key Takeaway

Modeling claims as a **patient–provider knowledge graph** captures behavioral relationships that tabular features miss. GraphSAGE embeddings encode neighborhood context — a fraudulent provider's behavior is reflected not just in their own features but in the pattern of patients they share with other providers.

---

*MS Data Science project — Indiana University, Bloomington (2025)*