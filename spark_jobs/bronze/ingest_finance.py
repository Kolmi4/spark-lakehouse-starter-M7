"""Bronze ingestion for finance data: fx_rates, invoices and expenses."""

from __future__ import annotations

import argparse
import os

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType

from spark_jobs.common.spark_session import (
    get_lakehouse_root,
    get_landing_root,
    get_spark_session,
    join_path,
)

# all columns as string, silver will cast them
FX_SCHEMA = StructType(
    [StructField(c, StringType()) for c in ["rate_date", "currency_from", "currency_to", "rate"]]
)

# issued_at and paid_at stay raw strings (mixed date formats are fixed in silver)
INVOICES_SCHEMA = StructType(
    [
        StructField(c, StringType())
        for c in ["inv_id", "client_id", "project_id", "amount", "currency", "issued_at", "paid_at"]
    ]
)

EXPENSES_SCHEMA = StructType(
    [
        StructField(c, StringType())
        for c in ["exp_id", "department", "category", "amount", "currency", "expense_date"]
    ]
)


def run(
    spark: SparkSession,
    batch_date: str,
    landing_root: str | None = None,
    lakehouse_root: str | None = None,
) -> None:
    landing = get_landing_root(landing_root)
    lakehouse = get_lakehouse_root(lakehouse_root)

    # fx rates - no files on weekends, then we just skip
    fx_file = join_path(landing, "fx_rates", f"date={batch_date}", "part-000.json")
    if os.path.exists(fx_file):
        fx = (
            spark.read.option("multiLine", "true")
            .schema(FX_SCHEMA)
            .json(fx_file)
            .withColumn("_batch_date", F.to_date(F.lit(batch_date)))
            .withColumn("_ingested_at", F.current_timestamp())
            .withColumn("_source_file", F.input_file_name())
        )
        # replace only this day, so a re-run does not make duplicates
        (
            fx.write.format("delta")
            .mode("overwrite")
            .partitionBy("_batch_date")
            .option("replaceWhere", f"_batch_date = '{batch_date}'")
            .save(join_path(lakehouse, "bronze", "fx_rates"))
        )
        print(f"bronze/fx_rates: {fx.count()} rows")
    else:
        print(f"no fx_rates file for {batch_date} (weekend), skipping")

    # invoices
    inv_file = join_path(landing, "invoices", f"date={batch_date}", "part-000.jsonl")
    if os.path.exists(inv_file):
        invoices = (
            spark.read.schema(INVOICES_SCHEMA)
            .json(inv_file)
            .withColumn("_batch_date", F.to_date(F.lit(batch_date)))
            .withColumn("_ingested_at", F.current_timestamp())
            .withColumn("_source_file", F.input_file_name())
        )
        (
            invoices.write.format("delta")
            .mode("overwrite")
            .partitionBy("_batch_date")
            .option("replaceWhere", f"_batch_date = '{batch_date}'")
            .save(join_path(lakehouse, "bronze", "invoices"))
        )
        print(f"bronze/invoices: {invoices.count()} rows")
    else:
        print(f"no invoices file for {batch_date}")

    # expenses
    exp_file = join_path(landing, "expenses", f"date={batch_date}", "part-000.csv")
    if os.path.exists(exp_file):
        expenses = (
            spark.read.option("header", "true")
            .schema(EXPENSES_SCHEMA)
            .csv(exp_file)
            .withColumn("_batch_date", F.to_date(F.lit(batch_date)))
            .withColumn("_ingested_at", F.current_timestamp())
            .withColumn("_source_file", F.input_file_name())
        )
        (
            expenses.write.format("delta")
            .mode("overwrite")
            .partitionBy("_batch_date")
            .option("replaceWhere", f"_batch_date = '{batch_date}'")
            .save(join_path(lakehouse, "bronze", "expenses"))
        )
        print(f"bronze/expenses: {expenses.count()} rows")
    else:
        print(f"no expenses file for {batch_date}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest Finance datasets into Bronze Delta.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--landing-root", default=None, help="Override Landing Zone path.")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("bronze-ingest-finance")
    try:
        run(spark, args.batch_date, args.landing_root, args.lakehouse_root)
    finally:
        spark.stop()
