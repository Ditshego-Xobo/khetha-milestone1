# Khetha Mutual – Milestone 1

## Data Structure & Problem Framing

### Project Overview

This project implements a data preparation pipeline for
Khetha Mutual using supervised machine learning techniques.

The pipeline supports two tasks:

- Classification: Fraud detection.
- Regression: Claim cost estimation.

### Key Features

- Automatic task type detection.
- Feature and target separation.
- Data leakage prevention.
- Stratified train/test splitting.
- Data validation and index alignment.
- Representativeness checks using a 5% threshold.
- Class imbalance diagnostics.

### Datasets

- claims_data.csv
- fraud_labels.csv
- vehicles.csv
- policyholders.csv
- geographic_risks.csv
- config.json

### Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Running the Pipeline

```bash
python khetha_data_pipeline.py
```

### Validation Results

- Total records: 10,000
- Training records: 8,000
- Testing records: 2,000
- Local validation tests: 12/12 passed
- Fraud minority class: 4.63%
- Class imbalance ratio: 20.60:1
- Regression representativeness warning:
  prior_claims_count (8.98% deviation)

Both classification and regression pipelines executed
successfully.

### Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn

### Project Status

Milestone 1 completed and locally validated.
Official autograder assessment pending.
