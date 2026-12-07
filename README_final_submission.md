# Customer Complaint Prioritization and Resolution Decision-Support Tool

**Team:** Srinivas Chary Kasoju and Wezzie Kumwenda  
**Course:** AA-5960-02 Master's Research Project  
**Purpose:** Manager-facing decision support for complaint escalation review and routing-change review.

## Live application

Access the deployed Streamlit application:

[Open the Customer Complaint Prioritization and Resolution Decision-Support Tool](https://customer-complaint-decision-tool-lysxpfh92q8q5tyc3p6rqn.streamlit.app/)

## Submission contents

- `Code/` — Streamlit application, modeling pipeline, training, data-generation, and validation scripts.
- `Data/` — SQLite database and CSV exports for all nine persisted tables.
- `models/` — final trained model artifact and evaluation metrics generated from the submitted data.
- `Validation/` — validation matrix, database validation summary, evidence index, and external user-testing record.
- `Documentation/` — data-generation/validation report, data dictionary, final report copy, and team contribution summary.
- `requirements.txt` — Python dependencies.

## Data provenance and responsible use

The complaint-level source information comes from the U.S. Consumer Financial Protection Bureau (CFPB) Consumer Complaint Database. The project scope contains 14,677 credit-card complaint records from September 2023 through September 2026.

The public CFPB data does not contain the internal operational fields needed for the prototype. Customer identifiers/types, workload, capacity, internal predictions, manager decisions, events, escalation outcomes, final departments, resolution time, and handling cost were synthetically generated for academic use with a fixed random seed of 42. These synthetic values are internally validated but are not real bank operating records and should not be interpreted as evidence of actual institutional behavior.

The submission does not contain private banking records, passwords, API keys, or confidential customer information.

## Environment

Recommended: Python 3.10+.

Install dependencies from the project root:

```bash
python -m pip install -r requirements.txt
```

## Reproduce the principal reported model outputs

The final processed datasets needed for the reported models are already included in `Data/`.

From the project root:

```bash
python Code/train.py
```

This creates:

- `models/final_models.joblib`
- `models/metrics.json`

The principal expected final-test results are approximately:

| KPI | Accuracy | Precision | Recall | F1 | ROC-AUC | Threshold |
|---|---:|---:|---:|---:|---:|---:|
| Escalation Risk | 55.53% | 51.12% | 86.31% | 64.21% | 0.644 | 0.35 |
| Routing Change Risk | 62.79% | 65.13% | 80.74% | 72.10% | 0.658 | 0.50 |

Small differences can occur if dependency versions differ substantially.

## Run database validation

```bash
python Code/validate_data.py Data/customer_complaints.db
```

The submitted validation summary reports zero critical database errors.

## Run the Streamlit prototype

After the model files exist:

```bash
streamlit run Code/app.py
```

The application includes:
1. Review a complaint
2. What-if comparison
3. Model reliability
4. Data and method

The predictions are intended to support manager review, not replace managerial judgment.

## Reproducing the synthetic database from the raw CFPB export

`Code/generate_dataset.py` contains the data-generation logic and uses random seed 42. The original raw CFPB export is not duplicated in this package because the final processed database and all nine table exports needed to reproduce the reported analyses are already included. The CFPB source is public and is documented in the project report and data documentation.

If the exact raw export used by the team is available, run the generation script with that file according to the data-generation documentation.

## Repository source

Project code was organized from the team repository:
`kumwendawez-cyber/customer-complaint-decision-tool`

## Important limitations

- Operational and outcome variables are synthetic.
- The project focuses on credit-card complaints.
- 2023 and 2026 are partial years.
- Model discrimination is moderate; predictions should be used for screening/review rather than automatic decisions.
- What-if results show changes in model predictions, not causal effects.
