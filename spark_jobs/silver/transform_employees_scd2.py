"""Silver SCD Type 2 history of employees, built from the daily snapshots.

Intervals are closed: [valid_from, valid_to]. The current row has valid_to = 9999-12-31.
"""

from __future__ import annotations

import argparse

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

from spark_jobs.common.spark_session import get_lakehouse_root, get_spark_session, join_path

TRACKED_COLUMNS = [
    "department",
    "role",
    "hourly_rate_eur",
    "is_active",
    "termination_date",
    "churn_type",
]


def run(
    spark: SparkSession,
    batch_date: str,
    lakehouse_root: str | None = None,
    run_id: str | None = None,
) -> None:
    lakehouse = get_lakehouse_root(lakehouse_root)

    emp = (
        spark.read.format("delta")
        .load(join_path(lakehouse, "bronze", "employees"))
        .filter(F.col("_batch_date") <= batch_date)
        .select(
            "emp_id",
            "full_name",
            "department",
            "role",
            "seniority_level",
            F.col("hourly_rate_eur").cast("double").alias("hourly_rate_eur"),
            F.to_date("hire_date").alias("hire_date"),
            F.to_date("last_promotion_date").alias("last_promotion_date"),
            "work_mode",
            F.col("distance_km").cast("double").alias("distance_km"),
            "manager_id",
            (F.lower("is_active") == "true").alias("is_active"),
            F.to_date("termination_date").alias("termination_date"),
            "churn_type",
            F.to_date("snapshot_date").alias("snapshot_date"),
        )
        .dropDuplicates(["emp_id", "snapshot_date"])
    )

    # one text value of the tracked columns, to see when something changed
    emp = emp.withColumn(
        "row_hash",
        F.sha2(
            F.concat_ws(
                "|", *[F.coalesce(F.col(c).cast("string"), F.lit("")) for c in TRACKED_COLUMNS]
            ),
            256,
        ),
    )

    w = Window.partitionBy("emp_id").orderBy("snapshot_date")
    changes = (
        emp.withColumn("prev_hash", F.lag("row_hash").over(w))
        .filter(F.col("prev_hash").isNull() | (F.col("prev_hash") != F.col("row_hash")))
        .drop("prev_hash")
    )

    # a version is valid until the day before the next version starts
    scd2 = (
        changes.withColumnRenamed("snapshot_date", "valid_from")
        .withColumn(
            "next_from",
            F.lead("valid_from").over(Window.partitionBy("emp_id").orderBy("valid_from")),
        )
        .withColumn(
            "valid_to",
            F.when(F.col("next_from").isNull(), F.to_date(F.lit("9999-12-31"))).otherwise(
                F.date_sub("next_from", 1)
            ),
        )
        .withColumn("is_current", F.col("next_from").isNull())
        .drop("next_from", "row_hash")
    )

    # rebuilt from all snapshots every run, so a re-run gives the same result
    scd2.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(
        join_path(lakehouse, "silver", "silver_employees_scd2")
    )
    print(f"silver_employees_scd2: {scd2.count()} rows")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build silver_employees_scd2 (SCD Type 2).")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    parser.add_argument("--run-id", default=None, help="Orchestrator run identifier.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("silver-transform-employees-scd2")
    try:
        run(spark, args.batch_date, args.lakehouse_root, args.run_id)
    finally:
        spark.stop()
