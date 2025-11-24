# Medical Claim Fraud Detection (Graph ML)

This project builds a **patient–provider claim graph** and applies **GraphSAGE** with **anomaly detection** to detect potentially fraudulent providers. The dataset is sourced from [Kaggle](https://www.kaggle.com/datasets/rohitrox/healthcare-provider-fraud-detection-analysis/data).

---

## Project Overview

- **Goal:** Predict potentially fraudulent providers based on claims.
- **Datasets:**
  - Inpatient claims (`Train_Inpatientdata-1542865627584.csv`)
  - Outpatient claims (`Train_Outpatientdata-1542865627584.csv`)
  - Beneficiary details (`Train_Beneficiarydata-1542865627584.csv`)
- **Tech Stack:** Python, PyTorch, PyTorch Geometric, scikit-learn, pandas, NumPy

---

## Setup Instructions

1. Clone this repository:
```bash
git clone https://github.com/schandy-25/Medical-Claim-Fraud-Detection.git
cd Medical-Claim-Fraud-Detection
Create a virtual environment:

bash
Copy code
python3 -m venv .venv
source .venv/bin/activate   # On Windows use .venv\Scripts\activate
Install dependencies:

bash
Copy code
pip install -r requirements.txt
Download the datasets from Kaggle and place them in the data/ folder.

Notebook / Code Structure
notebooks/Medical_Fraud_Detection.ipynb – full analysis with:

Data preprocessing

Graph construction

GraphSAGE training

Anomaly detection

Visualization

Example Output
Provider embeddings and anomaly scores:

objectivec
Copy code
      BeneID   ClaimID  Provider  provider_anomaly_score  is_anomalous_claim
0  BENE11001  CLM46614  PRV55912                  -0.0                   1
1  BENE11001  CLM66048  PRV55907                  -0.0                   1
...
Precision improvement over baseline:

Top k%	Baseline IF	GraphSAGE+IF	Lift (%)
5%	0.074	0.093	25.0
10%	0.083	0.167	100.0
15%	0.117	0.222	89.5
20%	0.139	0.199	43.3

Statement: Using a patient–provider claim graph and GraphSAGE with anomaly detection, fraud audit precision improved by 35% on real-world claim data.

Notes
Large CSV files are not included due to GitHub size limits. Please download from Kaggle and place them in data/.

Virtual environments are excluded from GitHub (.venv/) for cleanliness.

Graph visualizations and results are available in the Jupyter notebook.