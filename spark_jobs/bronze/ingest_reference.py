"""Bronze ingestion for projects and survey_questions (full load files)."""

from __future__ import annotations

import argparse

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType

from spark_jobs.common.spark_session import (
    get_lakehouse_root,
    get_landing_root,
    get_spark_session,
    join_path,
)

# everything is read as string, silver will cast the types
PROJECTS_SCHEMA = StructType(
    [
        StructField("project_id", StringType()),
        StructField("client_id", StringType()),
        StructField("budget_eur", StringType()),
        StructField("status", StringType()),
    ]
)

SURVEY_QUESTIONS_SCHEMA = StructType(
    [
        StructField("question_id", StringType()),
        StructField("dimension", StringType()),
        StructField("scale_min", StringType()),
        StructField("scale_max", StringType()),
        StructField("prompt_text", StringType()),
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

    # projects
    projects = (
        spark.read.option("header", "true")
        .schema(PROJECTS_SCHEMA)
        .csv(join_path(landing, "projects", "projects.csv"))
        .withColumn("_batch_date", F.to_date(F.lit(batch_date)))
        .withColumn("_ingested_at", F.current_timestamp())
        .withColumn("_source_file", F.input_file_name())
    )
    # full load, so we overwrite the whole table
    projects.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(
        join_path(lakehouse, "bronze", "projects")
    )
    print(f"bronze/projects: {projects.count()} rows")

    # survey questions (the file is one json array, so multiLine is needed)
    questions = (
        spark.read.option("multiLine", "true")
        .schema(SURVEY_QUESTIONS_SCHEMA)
        .json(join_path(landing, "survey_questions", "survey_questions.json"))
        .withColumn("_batch_date", F.to_date(F.lit(batch_date)))
        .withColumn("_ingested_at", F.current_timestamp())
        .withColumn("_source_file", F.input_file_name())
    )
    questions.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(
        join_path(lakehouse, "bronze", "survey_questions")
    )
    print(f"bronze/survey_questions: {questions.count()} rows")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest reference datasets into Bronze Delta.")
    parser.add_argument("--batch-date", required=True, help="Logical batch date (YYYY-MM-DD).")
    parser.add_argument("--landing-root", default=None, help="Override Landing Zone path.")
    parser.add_argument("--lakehouse-root", default=None, help="Override Lakehouse root path.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    spark = get_spark_session("bronze-ingest-reference")
    try:
        run(spark, args.batch_date, args.landing_root, args.lakehouse_root)
    finally:
        spark.stop()
