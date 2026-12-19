
import os
import json
from pathlib import Path

import boto3
from pyspark.sql import SparkSession
from pyspark.sql.functions import col

BASE = Path(__file__).resolve().parent
INPUT = BASE / "incoming_data"
OUTPUT = BASE / "processed"
OUTPUT.mkdir(exist_ok=True)

BUCKET = os.environ["B2_BUCKET_NAME"]

s3 = boto3.client(
    "s3",
    endpoint_url=os.environ["B2_ENDPOINT"],
    aws_access_key_id=os.environ["B2_KEY_ID"],
    aws_secret_access_key=os.environ["B2_APPLICATION_KEY"]
)

MANIFEST_KEY = "metadata/processed_manifest.json"

try:
    response = s3.get_object(Bucket=BUCKET, Key=MANIFEST_KEY)
    manifest = json.loads(response["Body"].read())
except s3.exceptions.NoSuchKey:
    manifest = {"processed_files": []}
except Exception as error:
    if "NoSuchKey" in str(error):
        manifest = {"processed_files": []}
    else:
        raise

processed = set(manifest.get("processed_files", []))

spark = (
    SparkSession.builder
    .appName("FraudShield")
    .master("local[*]")
    .getOrCreate()
)

try:
    files = sorted(INPUT.glob("*.csv"))
    new_files = [f for f in files if f.name not in processed]

    for file in new_files:
        batch = file.stem
        print("Processing:", file.name)

        df = spark.read.option("header", True).option(
            "inferSchema", True
        ).csv(str(file))

        df = df.dropDuplicates(["transaction_id"])

        df = (
            df.withColumn("amount", col("amount").cast("double"))
            .withColumn("transaction_hour", col("transaction_hour").cast("int"))
            .withColumnRenamed("is_fraud", "fraud_label")
        )

        accepted = df.filter(
            (col("amount") >= 0) &
            col("transaction_hour").between(0, 23)
        )

        rejected = df.subtract(accepted)

        for dataset, category in [
            (accepted, "accepted"),
            (rejected, "rejected")
        ]:
            local_path = OUTPUT / f"{category}_{batch}"
            dataset.write.mode("overwrite").parquet(str(local_path))

            for part in local_path.rglob("*.parquet"):
                key = f"processed/{category}/{batch}/{part.name}"
                s3.upload_file(str(part), BUCKET, key)

        processed.add(file.name)
        manifest["processed_files"] = sorted(processed)

        s3.put_object(
            Bucket=BUCKET,
            Key=MANIFEST_KEY,
            Body=json.dumps(manifest, indent=2),
            ContentType="application/json"
        )

        print("Accepted:", accepted.count())
        print("Rejected:", rejected.count())
        print("Completed:", file.name)

    if not new_files:
        print("No new batches to process.")

finally:
    spark.stop()
