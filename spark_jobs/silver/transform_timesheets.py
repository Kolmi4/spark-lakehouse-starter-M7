"""Silver timesheets: deduplicate by ts_id and quarantine invalid rows.

Tie-breaker for duplicates of the same ts_id: keep the row without DQ problems first,
then the row with the lowest hours.
"""

from __future__ import annotations

import argparse

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

from spark_jobs.common.spark_session import get_lakehouse_root, get_spark_session, join_path


def run(
    spark: SparkSession,
    batch_date: str,
    lakehouse_root: str | None = None,
    run_id: str | None = None,
) -> None:
    lakehouse = get_lakehouse_root(lakehouse_root)

    ts = (
        spark.read.format("delta")
        .load(join_path(lakehouse, "bronze", "timesheets"))
        .filter(F.col("_batch_date") == batch_date)
        .drop("_ingested_at", "_source_file")
    )

    # termination date of each employee (current SCD2 row)
    term = (
        spark.read.format("delta")
        .load(join_path(lakehouse, "silver", "silver_employees_scd2"))
        .filter("is_current")
        .select("emp_id", "termination_date")
    )
    ts = ts.join(term, "emp_id", "left")

    reasons = F.array(
        F.when(F.col("project_id").isNull(), F.lit("missing_project_id")),
        F.when(F.col("hours") <= 0, F.lit("hours_le_0")),
        F.when(F.col("hours") > 24, F.lit("hours_gt_24")),
        F.when(F.col("work_date") >= F.col("termination_date"), F.lit("after_termination")),
    )
    ts = ts.withColumn("dq_reasons", F.filter(reasons, lambda r: r.isNotNull()))

    w = Window.partitionBy("ts_id").orderBy(F.size("dq_reasons"), F.col("hours"))
    ts = ts.withColumn("rn", F.row_number().over(w)).filter("rn = 1").drop("rn")

    valid = ts.filter(F.size("dq_reasons") == 0).drop("dq_reasons", "termination_date")
    quarantine = ts.filter(F.size("dq_reasons") > 0).drop("termination_date")

    # replace only this batch_date, so a re-run does not make duplicates
    (
        valid.write.format("delta")
        .mode("overwrite")
        .partitionBy("_batch_date")
        .option("replaceWhere", f"_batch_date = '{batch_date}'")
        .save(join_path(lakehouse, "silver", "silver_timesheets"))
    )
    (
        quarantine.write.format("delta")
        .mode("overwrite")
        .partitionBy("_batch_date")
        .option("replaceWhere", f"_batch_date = '{batch_date}'")
        .save(join_path(lakehouse, "silver_quarantine", "timesheets"))
    )
    print(f"silver_timesheets: {valid.count()} valid, {quarantine.count()} quarantined")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transform bronze/timesheets into silver_timesheets."
    )
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    parser.add_argument("--run-id", default=None, help="Orchestrator run identifier.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("silver-transform-timesheets")
    try:
        run(spark, args.batch_date, args.lakehouse_root, args.run_id)
    finally:
        spark.stop()
