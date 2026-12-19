
import os
import json
from pathlib import Path

import boto3
from botocore.exceptions import ClientError
from pyspark.sql import SparkSession
from pyspark.sql.functions import col

# ---------------------------------
# 1. Project paths
# ---------------------------------

BASE = Path(__file__).resolve().parent
INPUT = BASE / "incoming_data"
OUTPUT = BASE / "processed"

OUTPUT.mkdir(parents=True, exist_ok=True)
INPUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------
# 2. Backblaze B2 configuration
# ---------------------------------

BUCKET = os.environ["B2_BUCKET_NAME"].strip()
ENDPOINT = os.environ["B2_ENDPOINT"].strip()
KEY_ID = os.environ["B2_KEY_ID"].strip()
APPLICATION_KEY = os.environ["B2_APPLICATION_KEY"].strip()

s3 = boto3.client(
    "s3",
    endpoint_url=ENDPOINT,
    region_name="us-east-005",
    aws_access_key_id=KEY_ID,
    aws_secret_access_key=APPLICATION_KEY
)

# ---------------------------------
# 3. Load cloud processing manifest
# ---------------------------------

MANIFEST_KEY = "metadata/processed_manifest.json"

try:
    response = s3.get_object(
        Bucket=BUCKET,
        Key=MANIFEST_KEY
    )

    manifest = json.loads(
        response["Body"].read().decode("utf-8")
    )

except ClientError as error:
    error_code = error.response.get("Error", {}).get("Code", "")

    if error_code in ("NoSuchKey", "404", "NotFound"):
        manifest = {"processed_files": []}
    else:
        raise

processed = set(manifest.get("processed_files", []))

# ---------------------------------
# 4. Start Spark
# ---------------------------------

spark = (
    SparkSession.builder
    .appName("FraudShield")
    .master("local[*]")
    .getOrCreate()
)

# ---------------------------------
# 5. Process new transaction batches
# ---------------------------------

try:
    files = sorted(INPUT.glob("*.csv"))

    new_files = [
        file for file in files
        if file.name not in processed
    ]

    if not new_files:
        print("No new batches to process.")

    for file in new_files:

        batch = file.stem

        print(f"\nProcessing: {file.name}")

        # Read CSV
        df = (
            spark.read
            .option("header", True)
            .option("inferSchema", True)
            .csv(str(file))
        )

        # Remove duplicate transactions
        df = df.dropDuplicates(["transaction_id"])

        # Data type conversion
        df = (
            df.withColumn("amount", col("amount").cast("double"))
            .withColumn(
                "transaction_hour",
                col("transaction_hour").cast("int")
            )
            .withColumnRenamed("is_fraud", "fraud_label")
        )

        # Data validation
        accepted = df.filter(
            col("amount").isNotNull() &
            col("transaction_hour").isNotNull() &
            (col("amount") >= 0) &
            col("transaction_hour").between(0, 23)
        )

        rejected = df.filter(
            col("amount").isNull() |
            col("transaction_hour").isNull() |
            (col("amount") < 0) |
            (~col("transaction_hour").between(0, 23))
        )

        accepted_count = accepted.count()
        rejected_count = rejected.count()

        # ---------------------------------
        # 6. Save as Parquet and upload to B2
        # ---------------------------------

        for dataset, category in [
            (accepted, "accepted"),
            (rejected, "rejected")
        ]:

            local_path = OUTPUT / f"{category}_{batch}"

            dataset.write.mode("overwrite").parquet(
                str(local_path)
            )

            for part in local_path.rglob("*.parquet"):

                relative_path = part.relative_to(local_path)

                key = (
                    f"processed/{category}/{batch}/"
                    f"{relative_path.as_posix()}"
                )

                s3.upload_file(
                    str(part),
                    BUCKET,
                    key
                )

                print(f"Uploaded: {key}")

        # ---------------------------------
        # 7. Update cloud manifest
        # ---------------------------------

        processed.add(file.name)

        manifest["processed_files"] = sorted(processed)

        s3.put_object(
            Bucket=BUCKET,
            Key=MANIFEST_KEY,
            Body=json.dumps(
                manifest,
                indent=2
            ).encode("utf-8"),
            ContentType="application/json"
        )

        print(f"Accepted transactions: {accepted_count}")
        print(f"Rejected transactions: {rejected_count}")
        print(f"Completed batch: {file.name}")

finally:
    spark.stop()
    print("\nFraudShield pipeline finished.")
