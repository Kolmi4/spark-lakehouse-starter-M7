"""Silver FX rates: daily calendar for all currency pairs, weekends filled with last known rate."""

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

    fx = (
        spark.read.format("delta")
        .load(join_path(lakehouse, "bronze", "fx_rates"))
        .filter(F.col("_batch_date") <= batch_date)
        .select(
            F.to_date("rate_date").alias("rate_date"),
            "currency_from",
            "currency_to",
            F.col("rate").cast("double").alias("rate"),
        )
        .dropDuplicates(["rate_date", "currency_from", "currency_to"])
    )

    # calendar from the first rate date until batch_date
    start_date = fx.agg(F.min("rate_date")).first()[0]
    calendar = spark.sql(
        f"SELECT explode(sequence(DATE '{start_date}', DATE '{batch_date}')) AS rate_date"
    )
    pairs = fx.select("currency_from", "currency_to").distinct()
    spine = calendar.crossJoin(pairs)

    # forward fill (LOCF) the missing weekend / holiday rates
    w = (
        Window.partitionBy("currency_from", "currency_to")
        .orderBy("rate_date")
        .rowsBetween(Window.unboundedPreceding, 0)
    )
    daily = spine.join(fx, ["rate_date", "currency_from", "currency_to"], "left").withColumn(
        "rate", F.last("rate", ignorenulls=True).over(w)
    )

    # small table, so it is rebuilt fully every run
    daily.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(
        join_path(lakehouse, "silver", "silver_fx_rates_daily")
    )
    print(f"silver_fx_rates_daily: {daily.count()} rows")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build silver_fx_rates_daily with LOCF.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    parser.add_argument("--run-id", default=None, help="Orchestrator run identifier.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("silver-transform-fx-rates")
    try:
        run(spark, args.batch_date, args.lakehouse_root, args.run_id)
    finally:
        spark.stop()
