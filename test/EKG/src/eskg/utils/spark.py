"""SparkSession lifecycle and DataFrame helpers."""

from __future__ import annotations

import gc
import os
from typing import Iterable, List, Optional

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import types as T

from eskg.model.config import Config
from eskg.utils.log import LOGGER


def result_limit(driver_memory: str) -> str:
    text = driver_memory.strip().lower()
    amount = int("".join(ch for ch in text if ch.isdigit()) or 4)
    gigabytes = amount if text.endswith("g") else max(1, amount // 1024)
    return f"{max(1, gigabytes // 3)}g"


def start_spark(config: Config) -> SparkSession:
    has_gpu = False
    try:
        import torch

        has_gpu = torch.cuda.is_available()
    except Exception:
        pass
    cpu_cores = os.cpu_count() or 2

    partitions = (
        int(config.spark_partitions)
        if getattr(config, "spark_partitions", None) and config.spark_partitions > 0
        else (2 if has_gpu else max(2, cpu_cores))
    )
    arrow_batch_size = "4096" if has_gpu else "2000"

    spark = (
        SparkSession.builder.appName("eskg")
        .master(f"local[{cpu_cores}]")
        .config("spark.driver.memory", config.driver_memory)
        .config("spark.driver.maxResultSize", result_limit(config.driver_memory))
        .config("spark.default.parallelism", str(partitions))
        .config("spark.ui.enabled", "false")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.execution.arrow.maxRecordsPerBatch", arrow_batch_size)
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .getOrCreate()
    )

    spark.conf.set("spark.sql.shuffle.partitions", str(partitions))
    spark.conf.set(
        "spark.sql.autoBroadcastJoinThreshold",
        str(int(config.auto_broadcast_join_threshold)),
    )

    sc = spark.sparkContext
    LOGGER.info(
        "Hardware mode: %s (CPU cores=%d)",
        "GPU-accelerated" if has_gpu else "CPU-only",
        cpu_cores,
    )
    LOGGER.info(
        "Spark master: %s | Partitions: %d | Driver memory: %s",
        sc.master,
        partitions,
        config.driver_memory,
    )
    return spark


def shutdown_spark(spark: Optional[SparkSession]) -> None:
    if spark is None:
        return

    try:
        spark.stop()
    except Exception:
        LOGGER.exception("Failed to stop SparkSession")

    gc.collect()


def drop_columns_if_present(df: DataFrame, columns: Iterable[str]) -> DataFrame:
    present = [c for c in columns if c in df.columns]
    return df.drop(*present) if present else df


def ids_frame(spark: SparkSession, ids: List[str]) -> DataFrame:
    schema = T.StructType([T.StructField("document_id", T.StringType())])
    return spark.createDataFrame([(i,) for i in ids], schema)
