"""Parquet store with atomic table swaps."""

from __future__ import annotations

import os
import shutil
from typing import List, Optional

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import types as T

from eskg.utils.io import swap_directory
from eskg.utils.log import LOGGER


class StoreManager:
    def __init__(self, spark: SparkSession, store_dir: str):
        self.spark = spark
        self.store_dir = store_dir
        os.makedirs(store_dir, exist_ok=True)

    def path(self, name: str) -> str:
        return os.path.join(self.store_dir, name)

    def exists(self, name: str) -> bool:
        return os.path.isdir(self.path(name))

    def read(self, name: str) -> Optional[DataFrame]:
        target = self.path(name)
        if self.exists(name):
            LOGGER.info("StoreManager: Reading parquet relation '%s' from %s", name, target)
            return self.spark.read.parquet(target)

        LOGGER.info("StoreManager: Table query '%s' at %s does not exist", name, target)
        return None

    def merge_table(self, name: str, new_df: Optional[DataFrame], drop_ids: List[str]) -> Optional[DataFrame]:
        final = self.path(name)
        temp = final + "__tmp"
        LOGGER.info(
            "StoreManager: Initiating merge process for table '%s' (dropping %d ids)",
            name,
            len(drop_ids),
        )
        parts: List[DataFrame] = []

        if self.exists(name):
            existing = self.spark.read.parquet(final)
            if drop_ids:
                schema = T.StructType([T.StructField("document_id", T.StringType())])
                drop_df = self.spark.createDataFrame([(i,) for i in drop_ids], schema)
                existing = existing.join(drop_df, "document_id", "left_anti")
            parts.append(existing)

        if new_df is not None:
            LOGGER.info(
                "StoreManager: Appending %d new records to partition merge stack",
                new_df.count(),
            )
            parts.append(new_df)

        if not parts:
            LOGGER.warning(
                "StoreManager: Empty merge stack for table '%s'; aborting operation",
                name,
            )
            return None

        merged = parts[0] if len(parts) == 1 else parts[0].unionByName(parts[1], allowMissingColumns=True)
        if os.path.exists(temp):
            shutil.rmtree(temp)
        LOGGER.info("StoreManager: Writing merged segments into transaction location %s", temp)
        merged.write.mode("overwrite").parquet(temp)
        swap_directory(temp, final)
        LOGGER.info("StoreManager: Swapped and finalized table '%s' at %s", name, final)
        return self.spark.read.parquet(final)

    def replace_table(self, name: str, df: DataFrame) -> DataFrame:
        final = self.path(name)
        temp = final + "__tmp"
        LOGGER.info(
            "StoreManager: Replacing database table '%s' entirely with new partition set",
            name,
        )
        if os.path.exists(temp):
            shutil.rmtree(temp)
        df.write.mode("overwrite").parquet(temp)
        swap_directory(temp, final)
        LOGGER.info("StoreManager: Replaced and finalized table '%s' at %s", name, final)
        return self.spark.read.parquet(final)
