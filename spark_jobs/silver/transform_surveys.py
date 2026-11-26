"""Silver surveys: one row per response and one row per answer (10 per response)."""

from __future__ import annotations

import argparse

from delta.tables import DeltaTable
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

from spark_jobs.common.spark_session import get_lakehouse_root, get_spark_session, join_path

ANSWERS_SCHEMA = (
    "array<struct<question_id:string,dimension:string,numeric_score:int,written_answer:string>>"
)


def run(
    spark: SparkSession,
    batch_date: str,
    lakehouse_root: str | None = None,
    run_id: str | None = None,
) -> None:
    lakehouse = get_lakehouse_root(lakehouse_root)

    # surveys start on day 9, before that the bronze table does not exist
    bronze_path = join_path(lakehouse, "bronze", "employee_surveys")
    if not DeltaTable.isDeltaTable(spark, bronze_path):
        print(f"no surveys for {batch_date}")
        return

    srv = (
        spark.read.format("delta")
        .load(bronze_path)
        .filter(F.col("_batch_date") == batch_date)
        .select(
            "survey_id",
            "emp_id",
            F.to_timestamp("submitted_at").alias("submitted_at"),
            F.col("enps_score").cast("int").alias("enps_score"),
            "overall_comment",
            "answers",
            "_batch_date",
        )
    )

    # no survey file on this day, nothing to do
    if srv.isEmpty():
        print(f"no surveys for {batch_date}")
        return

    # keep one row per survey_id (earliest submission)
    w = Window.partitionBy("survey_id").orderBy("submitted_at", "enps_score")
    srv = srv.withColumn("rn", F.row_number().over(w)).filter("rn = 1").drop("rn")

    # responses
    responses = srv.drop("answers").withColumn(
        "enps_category",
        F.when(F.col("enps_score").between(9, 10), "Promoter")
        .when(F.col("enps_score").between(7, 8), "Passive")
        .when(F.col("enps_score").between(0, 6), "Detractor"),
    )
    bad_responses = responses.filter(F.col("enps_category").isNull()).withColumn(
        "dq_reasons", F.array(F.lit("enps_score_out_of_range"))
    )
    responses = responses.filter(F.col("enps_category").isNotNull())

    # answers
    questions = (
        spark.read.format("delta")
        .load(join_path(lakehouse, "bronze", "survey_questions"))
        .select(
            "question_id",
            F.col("scale_min").cast("int").alias("scale_min"),
            F.col("scale_max").cast("int").alias("scale_max"),
        )
    )
    answers = (
        srv.select(
            "survey_id",
            "emp_id",
            "submitted_at",
            "_batch_date",
            F.explode(F.from_json("answers", ANSWERS_SCHEMA)).alias("a"),
        )
        .select("survey_id", "emp_id", "submitted_at", "_batch_date", "a.*")
        .join(questions, "question_id", "left")
        .withColumn("written_answer", F.trim("written_answer"))
        .withColumn(
            "written_answer",
            F.when(F.col("written_answer") == "", None).otherwise(F.col("written_answer")),
        )
        .withColumn("has_written_comment", F.col("written_answer").isNotNull())
    )
    in_range = F.col("numeric_score").between(F.col("scale_min"), F.col("scale_max"))
    bad_answers = answers.filter(~in_range | in_range.isNull()).withColumn(
        "dq_reasons", F.array(F.lit("score_out_of_range"))
    )
    answers = answers.filter(in_range)

    # replace only this batch_date, so a re-run does not make duplicates
    for df, path in [
        (responses, ("silver", "silver_survey_responses")),
        (answers, ("silver", "silver_survey_answers")),
        (bad_responses, ("silver_quarantine", "survey_responses")),
        (bad_answers, ("silver_quarantine", "survey_answers")),
    ]:
        (
            df.write.format("delta")
            .mode("overwrite")
            .partitionBy("_batch_date")
            .option("replaceWhere", f"_batch_date = '{batch_date}'")
            .save(join_path(lakehouse, *path))
        )
    print(
        f"surveys: {responses.count()} responses, {answers.count()} answers, "
        f"{bad_responses.count()} + {bad_answers.count()} quarantined"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transform bronze/employee_surveys into Silver.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    parser.add_argument("--run-id", default=None, help="Orchestrator run identifier.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("silver-transform-surveys")
    try:
        run(spark, args.batch_date, args.lakehouse_root, args.run_id)
    finally:
        spark.stop()
