# 🛡️ FraudShield – Credit Card Fraud Detection & Automated Data Engineering Pipeline

An end-to-end Credit Card Fraud Detection and Data Engineering project that combines machine learning, automated data processing, cloud object storage, workflow orchestration, and interactive business intelligence.

FraudShield simulates credit card transactions, processes and validates incoming data using PySpark, generates fraud predictions using a trained XGBoost model, stores processed datasets in Parquet format, and uploads the results to Backblaze B2 cloud storage through an automated GitHub Actions workflow.

The project also includes an interactive Power BI dashboard for monitoring transaction activity and analysing fraud-related insights.

---

## 📌 Project Overview

Credit card fraud detection is an important application of machine learning and data analytics. Financial transaction systems generate large volumes of data that need to be processed, validated, analysed, and monitored.

FraudShield demonstrates how machine learning and data engineering can work together in a single automated pipeline.

The project is designed to demonstrate:

- Automated transaction data generation.
- Data ingestion and processing.
- Data cleaning and validation using PySpark.
- Separation of accepted and rejected records.
- Fraud prediction using XGBoost.
- Conversion of processed datasets into Parquet format.
- Cloud storage using Backblaze B2.
- Scheduled workflow automation using GitHub Actions.
- Interactive data visualisation using Power BI.

**Note:** This project uses simulated transaction data. It is an educational portfolio project and is not connected to a real banking system or payment gateway.

---

## 🎯 Project Objectives

1. Build an automated transaction data processing pipeline.
2. Demonstrate practical data engineering concepts.
3. Integrate a trained machine learning model into a data pipeline.
4. Implement data quality checks and validation.
5. Store processed data in an efficient columnar format.
6. Upload pipeline outputs to cloud object storage.
7. Automate daily pipeline execution.
8. Build an interactive dashboard for transaction analysis.

---

## 🏗️ System Architecture

```text
          SIMULATED TRANSACTION DATA
                       |
                       v
             Python Data Generator
                       |
                       v
                Incoming CSV
                       |
                       v
              PYSPARK PROCESSING
                       |
             +---------+---------+
             |                   |
             v                   v
       Data Validation      Duplicate Checks
             |                   |
             +---------+---------+
                       |
                       v
              ACCEPTED / REJECTED
                       |
                       v
             XGBOOST FRAUD MODEL
                       |
                       v
              FRAUD PREDICTIONS
                       |
                       v
              PARQUET CONVERSION
                       |
                       v
              BACKBLAZE B2 STORAGE
                       |
                       v
             GITHUB ACTIONS AUTOMATION
                       |
                       v
                POWER BI DASHBOARD
```

---

## ⚙️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Transaction generation and pipeline development |
| Pandas | Data generation and CSV handling |
| PySpark | Distributed data processing and validation |
| XGBoost | Credit card fraud prediction |
| Scikit-learn | Machine learning preprocessing and model support |
| Joblib | Loading the trained model |
| Parquet | Efficient processed data storage |
| Backblaze B2 | Cloud object storage |
| Boto3 | S3-compatible cloud storage integration |
| GitHub Actions | Automated pipeline execution |
| Power BI | Interactive dashboard and analytics |
| Git & GitHub | Version control and project hosting |

---

## 🔄 Data Engineering Pipeline

### 1. Transaction Data Generation

The project uses Python to generate simulated credit card transactions.

Each execution generates 1,000 transaction records with attributes such as:

- Transaction ID
- Transaction amount
- Transaction hour
- Merchant category
- Foreign transaction indicator
- Location mismatch indicator
- Device trust score
- Transaction velocity in the last 24 hours
- Cardholder age
- Fraud label

The generated records are saved as timestamped CSV files.

Example:

```text
incoming_data/
    daily_transactions_20261221_121211.csv
```

Timestamped filenames help distinguish individual transaction batches.

### 2. Data Ingestion

The generated CSV files are read by the processing script.

The pipeline identifies new files using a processing manifest stored in Backblaze B2.

This helps prevent the same input filename from being processed again.

Original CSV files are uploaded to the incoming storage location.

### 3. Data Cleaning and Validation

PySpark is used to process transaction records.

The pipeline performs validation checks such as:

- Transaction ID should not be null.
- Transaction amount should not be null.
- Transaction amount should not be negative.
- Transaction hour should be within the valid range of 0–23.
- Duplicate transaction IDs are removed from the accepted records.

Records are separated into two categories:

**Accepted Records**

Transactions that pass the configured validation checks.

**Rejected Records**

Transactions that fail the validation conditions.

Missing merchant categories in accepted records are replaced with `Unknown`.

The original `is_fraud` column is renamed to `fraud_label` in the processed datasets.

### 4. Machine Learning Integration

FraudShield integrates a previously trained XGBoost classification model.

The model is loaded into the processing pipeline and used to generate fraud predictions.

The model uses the following features:

```python
model_features = [
    "amount",
    "transaction_hour",
    "merchant_category",
    "foreign_transaction",
    "location_mismatch",
    "device_trust_score",
    "velocity_last_24h",
    "cardholder_age"
]
```

The model generates:

- Fraud prediction.
- Fraud probability.

The prediction output includes the original transaction information along with the prediction results.

**Important:** The model is trained separately from the automated processing pipeline. The pipeline loads the existing trained model to perform inference.

### 5. Parquet Data Storage

After processing, datasets are converted into Parquet format.

The project stores separate outputs for:

- Accepted transactions.
- Rejected transactions.
- Fraud predictions.

Parquet is a columnar storage format that is useful for analytical workloads and efficient data retrieval.

Example:

```text
processed/
    daily_transactions_20261221_121211/
        accepted/
            part-....snappy.parquet
        rejected/
            part-....snappy.parquet
        predictions/
            part-....snappy.parquet
```

### 6. Cloud Storage – Backblaze B2

The processed datasets are uploaded to Backblaze B2 using its S3-compatible API and Boto3.

The project uses separate storage prefixes:

| Storage Prefix | Purpose |
|---|---|
| incoming/ | Original transaction CSV files |
| processed/ | Accepted, rejected and prediction Parquet outputs |
| metadata/ | Pipeline metadata |
| tracking/ | Processed-file tracking manifest |

The processing manifest helps identify previously processed input files.

Backblaze B2 provides persistent cloud storage for pipeline outputs beyond the lifetime of an individual GitHub Actions runner.

### 7. Automated Execution – GitHub Actions

GitHub Actions is used to automate the complete pipeline.

The workflow executes these steps:

1. Checks out the GitHub repository.
2. Sets up Python.
3. Sets up Java for PySpark.
4. Installs project dependencies.
5. Generates simulated transaction data.
6. Runs the PySpark processing pipeline.
7. Loads the trained XGBoost model.
8. Generates fraud predictions.
9. Saves processed datasets as Parquet.
10. Uploads outputs to Backblaze B2.

The workflow supports:

- Scheduled execution.
- Manual execution through GitHub Actions.

The configured schedule is:

```yaml
on:
  schedule:
    - cron: "30 3 * * *"
  workflow_dispatch:
```

The scheduled execution is configured for 03:30 UTC, equivalent to 09:00 AM Indian Standard Time.

Cloud credentials are configured through GitHub repository secrets rather than being hardcoded in the source code.

---

## 📊 Power BI Dashboard

FraudShield includes an interactive Power BI dashboard to analyse transaction activity and fraud prediction results.

The dashboard provides a visual overview of the processed transaction data.

### Dashboard Analysis

The dashboard can be used to explore:

- Total transaction volume.
- Fraudulent transaction activity.
- Transaction distribution by category.
- Transaction amount analysis.
- Fraud prediction insights.
- Transaction patterns and trends.

### Dashboard Screenshots

Add your actual dashboard screenshot below.

```markdown
![FraudShield Power BI Dashboard](dashboard/dashboard_screenshot.png)
```

### Power BI File

The complete Power BI report is included in the repository.

```text
dashboard/
    FraudShield_Dashboard.pbix
    dashboard_screenshot.png
```

Download the `.pbix` file and open it using Microsoft Power BI Desktop to explore the report.

**Note:** Dashboard refresh depends on its configured data source and refresh setup. Uploading new files to Backblaze B2 does not automatically refresh a locally opened Power BI report.

---

## 📁 Project Structure

```text
FraudShield/
│
├── .github/
│   └── workflows/
│       └── pipeline.yml
│
├── dashboard/
│   ├── FraudShield_Dashboard.pbix
│   └── dashboard_screenshot.png
│
├── models/
│   └── xgb_model.pkl
│
├── incoming_data/
│
├── processed/
│
├── generate_transactions.py
├── process_transactions.py
├── requirements.txt
├── README.md
└── .gitignore
```

Actual generated data and local output folders may be excluded from Git using `.gitignore`, because persistent processed outputs are stored in Backblaze B2.

---

## 🚀 Installation and Setup

### Prerequisites

- Python 3.10
- Java 17
- Git
- A Backblaze B2 bucket
- GitHub account
- Power BI Desktop (for dashboard exploration)

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd FraudShield
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Configure Cloud Credentials

Configure the following GitHub repository secrets:

```text
B2_KEY_ID
B2_APPLICATION_KEY
B2_BUCKET_NAME
B2_ENDPOINT
```

Do not place actual credentials in your Python scripts or commit them to GitHub.

### Step 4: Generate Transaction Data

```bash
python generate_transactions.py
```

### Step 5: Run the Processing Pipeline

```bash
python process_transactions.py
```

The processing script requires the trained model file and configured Backblaze B2 credentials.

### Step 6: Run the Automated Workflow

Open the repository on GitHub.

Navigate to:

```text
Actions → FraudShield Data Pipeline → Run workflow
```

The pipeline can also run automatically according to its configured schedule.

---

## 📈 Current Pipeline Execution

The first successful automated GitHub Actions execution demonstrated:

| Pipeline Activity | Result |
|---|---|
| Transaction generation | 1,000 records |
| CSV files detected | 1 |
| New CSV files processed | 1 |
| Accepted transactions | 1,000 |
| Rejected transactions | 0 |
| XGBoost predictions | 1,000 |
| Parquet generation | Successful |
| Backblaze B2 uploads | Successful |
| Processing manifest update | Successful |
| GitHub Actions workflow | Successful |

These results represent one successful execution, not a guarantee of the same results for every future batch.

---
## 👨‍💻 Author

**S.VISHAL**

BCA Data Science Student  
Aspiring Data Scientist | ML Engineer | Data Engineer

Interested in Machine Learning, Data Engineering, Python, and Data Analytics.
