"""Bronze ingestion for crm_events and employee_surveys (jsonl files)."""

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

# payload is read as string, so we keep the raw json text
# (the fields inside are different for each event_type)
CRM_SCHEMA = StructType(
    [
        StructField(c, StringType())
        for c in ["event_id", "client_id", "event_type", "timestamp", "payload"]
    ]
)

# answers is also kept as raw json text, silver will parse it
SURVEYS_SCHEMA = StructType(
    [
        StructField(c, StringType())
        for c in ["survey_id", "emp_id", "submitted_at", "enps_score", "overall_comment", "answers"]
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

    # crm events
    crm_file = join_path(landing, "crm_events", f"date={batch_date}", "part-000.jsonl")
    if os.path.exists(crm_file):
        crm = (
            spark.read.schema(CRM_SCHEMA)
            .json(crm_file)
            .withColumn("_batch_date", F.to_date(F.lit(batch_date)))
            .withColumn("_ingested_at", F.current_timestamp())
            .withColumn("_source_file", F.input_file_name())
        )
        # replace only this day, so a re-run does not make duplicates
        (
            crm.write.format("delta")
            .mode("overwrite")
            .partitionBy("_batch_date")
            .option("replaceWhere", f"_batch_date = '{batch_date}'")
            .save(join_path(lakehouse, "bronze", "crm_events"))
        )
        print(f"bronze/crm_events: {crm.count()} rows")
    else:
        print(f"no crm_events file for {batch_date}")

    # surveys only come on survey wave days, other days have no file
    srv_file = join_path(landing, "employee_surveys", f"date={batch_date}", "part-000.jsonl")
    if os.path.exists(srv_file):
        surveys = (
            spark.read.schema(SURVEYS_SCHEMA)
            .json(srv_file)
            .withColumn("_batch_date", F.to_date(F.lit(batch_date)))
            .withColumn("_ingested_at", F.current_timestamp())
            .withColumn("_source_file", F.input_file_name())
        )
        (
            surveys.write.format("delta")
            .mode("overwrite")
            .partitionBy("_batch_date")
            .option("replaceWhere", f"_batch_date = '{batch_date}'")
            .save(join_path(lakehouse, "bronze", "employee_surveys"))
        )
        print(f"bronze/employee_surveys: {surveys.count()} rows")
    else:
        print(f"no employee_surveys file for {batch_date} (no survey that day), skipping")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest CRM & Survey datasets into Bronze Delta.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--landing-root", default=None, help="Override Landing Zone path.")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("bronze-ingest-crm-surveys")
    try:
        run(spark, args.batch_date, args.landing_root, args.lakehouse_root)
    finally:
        spark.stop()
