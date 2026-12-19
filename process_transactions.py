
import os
import json
import joblib
import boto3
import pandas as pd

from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lit
from botocore.config import Config
from botocore.exceptions import ClientError


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

INCOMING_DIR = BASE_DIR / "incoming_data"
PROCESSED_DIR = BASE_DIR / "processed"
MODEL_PATH = BASE_DIR / "xgb_model.pkl"

INCOMING_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. BACKBLAZE B2 CONFIGURATION
# --------------------------------------------------

key_id = os.environ["B2_KEY_ID"].strip()
application_key = os.environ["B2_APPLICATION_KEY"].strip()
bucket_name = os.environ["B2_BUCKET_NAME"].strip()
endpoint = os.environ["B2_ENDPOINT"].strip()

s3 = boto3.client(
    "s3",
    endpoint_url=endpoint,
    aws_access_key_id=key_id,
    aws_secret_access_key=application_key,
    region_name="us-east-005",
    config=Config(signature_version="s3v4")
)

print("Connected to Backblaze B2")


# --------------------------------------------------
# 3. START PYSPARK
# --------------------------------------------------

spark = (
    SparkSession.builder
    .appName("FraudShieldPipeline")
    .getOrCreate()
)

print("PySpark started")


try:

    # --------------------------------------------------
    # 4. LOAD EXISTING XGBOOST MODEL
    # --------------------------------------------------

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "xgb_model.pkl not found in project folder"
        )

    model = joblib.load(MODEL_PATH)

    if not hasattr(model, "feature_names_in_"):
        raise ValueError(
            "The saved model does not expose feature_names_in_. "
            "Check the model before running predictions."
        )

    model_features = list(model.feature_names_in_)

    forbidden_features = [
        feature for feature in model_features
        if feature in [
            "transaction_id",
            "is_fraud",
            "fraud_label"
        ]
    ]

    if forbidden_features:
        raise ValueError(
            f"Invalid model input features: {forbidden_features}. "
            "The model must be trained without transaction_id "
            "and the actual fraud label."
        )

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "The saved model does not support predict_proba()."
        )

    if not hasattr(model, "classes_"):
        raise ValueError(
            "The saved model does not expose classes_."
        )

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            "Fraud class 1 was not found in the model classes."
        )

    fraud_index = classes.index(1)

    print("XGBoost model loaded successfully")
    print("Model features:", model_features)


    # --------------------------------------------------
    # 5. READ PROCESSING MANIFEST
    # --------------------------------------------------

    manifest_key = "tracking/processed_files.json"

    try:
        response = s3.get_object(
            Bucket=bucket_name,
            Key=manifest_key
        )

        manifest = json.loads(
            response["Body"].read().decode("utf-8")
        )

    except ClientError as error:

        error_code = error.response["Error"]["Code"]

        if error_code in ["NoSuchKey", "404", "NotFound"]:
            manifest = {"processed_files": []}
        else:
            raise

    processed_files = set(
        manifest.get("processed_files", [])
    )


    # --------------------------------------------------
    # 6. FIND NEW CSV FILES
    # --------------------------------------------------

    csv_files = sorted(INCOMING_DIR.glob("*.csv"))

    new_files = [
        file_path
        for file_path in csv_files
        if file_path.name not in processed_files
    ]

    print("Total CSV files:", len(csv_files))
    print("New CSV files:", len(new_files))

    if not new_files:
        print("No new transactions to process.")


    # --------------------------------------------------
    # 7. PROCESS EACH NEW BATCH
    # --------------------------------------------------

    for file_path in new_files:

        batch_name = file_path.stem

        print("\nProcessing batch:", batch_name)

        # Upload original CSV
        s3.upload_file(
            str(file_path),
            bucket_name,
            f"incoming/{file_path.name}"
        )

        # Read CSV using PySpark
        raw_df = (
            spark.read
            .option("header", True)
            .option("inferSchema", True)
            .csv(str(file_path))
        )

        print("Original transactions:", raw_df.count())

        required_columns = [
            "transaction_id",
            "amount",
            "transaction_hour",
            "is_fraud"
        ]

        missing_columns = [
            name for name in required_columns
            if name not in raw_df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

        # Remove duplicate transaction IDs
        raw_df = raw_df.dropDuplicates(["transaction_id"])

        # --------------------------------------------------
        # 8. DATA VALIDATION AND CLEANING
        # --------------------------------------------------

        valid_condition = (
            col("transaction_id").isNotNull()
            & col("amount").isNotNull()
            & (col("amount") >= 0)
            & col("transaction_hour").isNotNull()
            & (col("transaction_hour") >= 0)
            & (col("transaction_hour") <= 23)
        )

        accepted_df = (
            raw_df
            .filter(valid_condition)
            .fillna({"merchant_category": "Unknown"})
            .withColumnRenamed("is_fraud", "fraud_label")
        )

        rejected_df = (
            raw_df
            .filter(~valid_condition)
            .withColumnRenamed("is_fraud", "fraud_label")
        )

        accepted_count = accepted_df.count()
        rejected_count = rejected_df.count()

        print("Accepted transactions:", accepted_count)
        print("Rejected transactions:", rejected_count)


        # --------------------------------------------------
        # 9. XGBOOST FRAUD PREDICTION
        # --------------------------------------------------

        if accepted_count > 0:

            pdf = accepted_df.toPandas()

            missing_features = [
                feature
                for feature in model_features
                if feature not in pdf.columns
            ]

            if missing_features:
                raise ValueError(
                    f"Incoming data is missing model features: "
                    f"{missing_features}"
                )

            # Select only the model's original input features.
            # Actual fraud_label and transaction_id are excluded.
            X = pdf[model_features].copy()

            # Check for missing model input values
            if X.isnull().any().any():
                missing_values = (
                    X.columns[X.isnull().any()].tolist()
                )

                raise ValueError(
                    "Missing values found in model features: "
                    f"{missing_values}. Apply the same preprocessing "
                    "used during model training."
                )

            # Generate predictions
            predictions = model.predict(X)

            # Generate fraud probabilities
            probabilities = model.predict_proba(X)

            # Store prediction results separately from actual labels
            pdf["fraud_prediction"] = predictions.astype(int)

            pdf["fraud_probability"] = (
                probabilities[:, fraud_index]
            ).astype(float)

            # Convert prediction results back to Spark
            predictions_df = spark.createDataFrame(pdf)

            print("XGBoost predictions generated:", len(pdf))

        else:

            predictions_df = (
                accepted_df
                .withColumn(
                    "fraud_prediction",
                    lit(None).cast("integer")
                )
                .withColumn(
                    "fraud_probability",
                    lit(None).cast("double")
                )
            )

            print("No accepted transactions for prediction.")


        # --------------------------------------------------
        # 10. SAVE PARQUET FILES
        # --------------------------------------------------

        batch_output = PROCESSED_DIR / batch_name

        accepted_path = batch_output / "accepted"
        rejected_path = batch_output / "rejected"
        predictions_path = batch_output / "predictions"

        predictions_df.write.mode("overwrite").parquet(
            str(predictions_path)
        )

        accepted_df.write.mode("overwrite").parquet(
            str(accepted_path)
        )

        rejected_df.write.mode("overwrite").parquet(
            str(rejected_path)
        )

        print("Accepted, rejected and predictions Parquet saved.")


        # --------------------------------------------------
        # 11. UPLOAD PARQUET FILES TO BACKBLAZE B2
        # --------------------------------------------------

        for folder_name in [
            "accepted",
            "rejected",
            "predictions"
        ]:

            folder_path = batch_output / folder_name

            for parquet_file in folder_path.rglob("*.parquet"):

                relative_path = parquet_file.relative_to(
                    PROCESSED_DIR
                )

                object_key = (
                    f"processed/{relative_path.as_posix()}"
                )

                s3.upload_file(
                    str(parquet_file),
                    bucket_name,
                    object_key
                )

                print("Uploaded:", object_key)


        # --------------------------------------------------
        # 12. UPDATE MANIFEST AFTER SUCCESSFUL UPLOAD
        # --------------------------------------------------

        processed_files.add(file_path.name)

        manifest = {
            "processed_files": sorted(processed_files)
        }

        s3.put_object(
            Bucket=bucket_name,
            Key=manifest_key,
            Body=json.dumps(
                manifest,
                indent=4
            ).encode("utf-8"),
            ContentType="application/json"
        )

        print("Manifest updated successfully.")


    # --------------------------------------------------
    # 13. PIPELINE COMPLETED
    # --------------------------------------------------

    print("\nFraudShield pipeline completed successfully!")


finally:

    spark.stop()
    print("PySpark stopped.")
