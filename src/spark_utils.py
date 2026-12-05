"""Shared Spark session and cross-platform Parquet I/O helpers."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pyarrow.parquet as pq
import pyspark
from pyspark.sql import DataFrame, SparkSession


def create_spark_session(
    app_name: str = "InstacartRepurchase",
    driver_memory: str = "4g",
    shuffle_partitions: int = 16,
) -> SparkSession:
    """Create a local SparkSession with Windows UTF-8 / Arrow defaults."""
    os.environ.setdefault("SPARK_HOME", os.path.dirname(pyspark.__file__))
    os.environ.setdefault("JAVA_TOOL_OPTIONS", "-Dfile.encoding=UTF-8")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    spark = (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def save_parquet(df: DataFrame, output_path: str | Path) -> Path:
    """Write a Spark DataFrame to Parquet, falling back to Arrow on Windows without winutils."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # On Linux/macOS or Windows with HADOOP_HOME configured, native Spark write works directly.
    if os.name != "nt" or os.environ.get("HADOOP_HOME"):
        df.write.mode("overwrite").parquet(str(path))
        return path

    # On Windows without winutils.exe/hadoop.dll, Spark's Hadoop committer raises UnsatisfiedLinkError.
    table = df.toArrow()
    pq.write_table(table, str(path), compression="snappy")
    return path
