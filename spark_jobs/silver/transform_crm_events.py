"""Silver CRM events: parse timestamp and payload fields, add client info.

Skew: VIP_CORP_001 has about 45% of all events. silver_clients is small (300 rows),
so it is broadcast to every executor and the big events table is not shuffled.
"""

from __future__ import annotations

import argparse

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from spark_jobs.common.spark_session import get_lakehouse_root, get_spark_session, join_path

# (field in payload, new column, type) for every event type
PAYLOAD_FIELDS = [
    ("path", "page_path", "string"),
    ("duration_sec", "page_duration_sec", "int"),
    ("device", "device", "string"),
    ("ticket_id", "ticket_id", "string"),
    ("severity", "ticket_severity", "string"),
    ("sla_hours", "ticket_sla_hours", "int"),
    ("endpoint", "api_endpoint", "string"),
    ("status_code", "api_status_code", "int"),
    ("latency_ms", "api_latency_ms", "int"),
    ("opportunity_id", "opportunity_id", "string"),
    ("stage", "renewal_stage", "string"),
    ("arr_delta_eur", "arr_delta_eur", "double"),
    ("probability", "renewal_probability", "double"),
    ("meeting_type", "meeting_type", "string"),
    ("attendees_count", "meeting_attendees", "int"),
    ("outcome", "meeting_outcome", "string"),
]


def run(
    spark: SparkSession,
    batch_date: str,
    lakehouse_root: str | None = None,
    run_id: str | None = None,
) -> None:
    lakehouse = get_lakehouse_root(lakehouse_root)

    crm = (
        spark.read.format("delta")
        .load(join_path(lakehouse, "bronze", "crm_events"))
        .filter(F.col("_batch_date") == batch_date)
        .dropDuplicates(["event_id"])
        .withColumn("event_ts", F.to_timestamp("timestamp"))
        .withColumn("event_date", F.to_date("event_ts"))
        .withColumnRenamed("payload", "payload_raw")
    )
    for field, name, dtype in PAYLOAD_FIELDS:
        crm = crm.withColumn(name, F.get_json_object("payload_raw", f"$.{field}").cast(dtype))

    clients = (
        spark.read.format("delta")
        .load(join_path(lakehouse, "silver", "silver_clients"))
        .select("client_id", "client_name", F.col("tier").alias("client_tier"))
    )

    # broadcast join for the skewed client_id
    crm = crm.join(F.broadcast(clients), "client_id", "left").drop(
        "timestamp", "_ingested_at", "_source_file"
    )

    (
        crm.write.format("delta")
        .mode("overwrite")
        .partitionBy("_batch_date")
        .option("replaceWhere", f"_batch_date = '{batch_date}'")
        .save(join_path(lakehouse, "silver", "silver_crm_events"))
    )
    print(f"silver_crm_events: {crm.count()} rows")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transform bronze/crm_events into Silver.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    parser.add_argument("--run-id", default=None, help="Orchestrator run identifier.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("silver-transform-crm-events")
    try:
        run(spark, args.batch_date, args.lakehouse_root, args.run_id)
    finally:
        spark.stop()
