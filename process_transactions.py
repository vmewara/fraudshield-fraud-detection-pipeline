
import os
import glob
from datetime import datetime
from pyspark.sql import SparkSession
from pyspark.sql.functions import col

spark = SparkSession.builder \
    .appName("CreditCardFraudPipeline") \
    .master("local[*]") \
    .getOrCreate()

files = glob.glob("/content/incoming_data/*.csv")

if not files:
    raise Exception("No CSV files found")

latest_file = max(files, key=os.path.getmtime)
print("Processing:", latest_file)

df = spark.read.option("header", True).option("inferSchema", True).csv(latest_file)

df = df.dropDuplicates(["transaction_id"])

df = df.withColumn("amount", col("amount").cast("double")) \
       .withColumn("transaction_hour", col("transaction_hour").cast("int"))

df = df.withColumnRenamed("is_fraud", "fraud_label")

accepted = df.filter(
    (col("amount") >= 0) &
    (col("transaction_hour").between(0, 23))
)

rejected = df.subtract(accepted)

batch_id = datetime.now().strftime("%Y%m%d_%H%M%S")

accepted_path = f"/content/processed/accepted_{batch_id}"
rejected_path = f"/content/processed/rejected_{batch_id}"

accepted.write.mode("overwrite").parquet(accepted_path)
rejected.write.mode("overwrite").parquet(rejected_path)

print("Accepted:", accepted.count())
print("Rejected:", rejected.count())
print("Saved:", accepted_path, rejected_path)

spark.stop()
