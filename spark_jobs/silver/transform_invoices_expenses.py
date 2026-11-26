"""Silver invoices and expenses, converted to EUR with silver_fx_rates_daily.

Also builds silver_projects, which is needed for the invoice project check.
Tie-breaker for duplicate exp_id: keep the row with the lowest amount.
"""

from __future__ import annotations

import argparse

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

from spark_jobs.common.spark_session import get_lakehouse_root, get_spark_session, join_path


def parse_date(col_name: str):
    # dates come as YYYY-MM-DD or DD.MM.YYYY
    return F.coalesce(F.to_date(col_name, "yyyy-MM-dd"), F.to_date(col_name, "dd.MM.yyyy"))


def run(
    spark: SparkSession,
    batch_date: str,
    lakehouse_root: str | None = None,
    run_id: str | None = None,
) -> None:
    lakehouse = get_lakehouse_root(lakehouse_root)

    # projects
    projects = (
        spark.read.format("delta")
        .load(join_path(lakehouse, "bronze", "projects"))
        .select(
            "project_id",
            "client_id",
            F.col("budget_eur").cast("double").alias("budget_eur"),
            "status",
        )
        .dropDuplicates(["project_id"])
    )
    projects.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(
        join_path(lakehouse, "silver", "silver_projects")
    )

    # rates to EUR, EUR itself gets rate 1.0
    fx = (
        spark.read.format("delta")
        .load(join_path(lakehouse, "silver", "silver_fx_rates_daily"))
        .filter(F.col("currency_to") == "EUR")
        .select(F.col("rate_date"), F.col("currency_from").alias("currency"), "rate")
    )

    # invoices
    inv = (
        spark.read.format("delta")
        .load(join_path(lakehouse, "bronze", "invoices"))
        .filter(F.col("_batch_date") == batch_date)
        .select(
            "inv_id",
            "client_id",
            "project_id",
            F.col("amount").cast("double").alias("amount"),
            "currency",
            "issued_at",
            "paid_at",
            parse_date("issued_at").alias("issued_date"),
            parse_date("paid_at").alias("paid_date"),
            "_batch_date",
        )
    )

    # invoices with a project that does not exist go to quarantine
    orphans = inv.join(projects, "project_id", "left_anti").withColumn(
        "dq_reasons", F.array(F.lit("orphan_project_id"))
    )
    inv = inv.join(projects.select("project_id"), "project_id", "left_semi")

    inv = (
        inv.join(
            fx.withColumnRenamed("rate_date", "issued_date"), ["issued_date", "currency"], "left"
        )
        .withColumn("fx_rate", F.when(F.col("currency") == "EUR", 1.0).otherwise(F.col("rate")))
        .drop("rate")
        .withColumn("is_credit_note", F.col("amount") < 0)
        .withColumn("amount_eur", F.round(F.abs(F.col("amount")) * F.col("fx_rate"), 2))
        .withColumn("net_amount_eur", F.round(F.col("amount") * F.col("fx_rate"), 2))
    )

    (
        inv.write.format("delta")
        .mode("overwrite")
        .partitionBy("_batch_date")
        .option("replaceWhere", f"_batch_date = '{batch_date}'")
        .save(join_path(lakehouse, "silver", "silver_invoices"))
    )
    (
        orphans.write.format("delta")
        .mode("overwrite")
        .partitionBy("_batch_date")
        .option("replaceWhere", f"_batch_date = '{batch_date}'")
        .save(join_path(lakehouse, "silver_quarantine", "invoices"))
    )
    print(f"silver_invoices: {inv.count()} valid, {orphans.count()} quarantined")

    # expenses
    exp = (
        spark.read.format("delta")
        .load(join_path(lakehouse, "bronze", "expenses"))
        .filter(F.col("_batch_date") == batch_date)
        .select(
            "exp_id",
            "department",
            "category",
            F.col("amount").cast("double").alias("amount"),
            "currency",
            F.to_date("expense_date").alias("expense_date"),
            "_batch_date",
        )
    )
    w = Window.partitionBy("exp_id").orderBy("amount")
    exp = exp.withColumn("rn", F.row_number().over(w)).filter("rn = 1").drop("rn")

    exp = (
        exp.join(
            fx.withColumnRenamed("rate_date", "expense_date"), ["expense_date", "currency"], "left"
        )
        .withColumn("fx_rate", F.when(F.col("currency") == "EUR", 1.0).otherwise(F.col("rate")))
        .drop("rate")
        .withColumn("amount_eur", F.round(F.col("amount") * F.col("fx_rate"), 2))
    )

    (
        exp.write.format("delta")
        .mode("overwrite")
        .partitionBy("_batch_date")
        .option("replaceWhere", f"_batch_date = '{batch_date}'")
        .save(join_path(lakehouse, "silver", "silver_expenses"))
    )
    print(f"silver_expenses: {exp.count()} rows")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transform invoices & expenses into Silver.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    parser.add_argument("--run-id", default=None, help="Orchestrator run identifier.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("silver-transform-invoices-expenses")
    try:
        run(spark, args.batch_date, args.lakehouse_root, args.run_id)
    finally:
        spark.stop()
