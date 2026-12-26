from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

from pyspark.sql import DataFrame, SparkSession

from eskg.model.change_plan import ChangePlan
from eskg.model.config import Config
from eskg.model.status import RunReport
from eskg.tasks.acquisition.nlp_batch import NlpBatchManager
from eskg.tasks.acquisition.sampler import WikipediaSampler
from eskg.tasks.evolution.registry import DocumentRegistry
from eskg.tasks.evolution.store import StoreManager
from eskg.utils.io import read_json
from eskg.utils.log import LOGGER
from eskg.utils.monitor import ResourceMonitor
from eskg.utils.spark import shutdown_spark, start_spark


class PipelineContext:
    def __init__(self, config: Config):
        self.config = config
        self.snapshot_id = config.resolved_snapshot_id()
        self.run_dir = os.path.join(config.output_dir, "runs", self.snapshot_id)
        os.makedirs(self.run_dir, exist_ok=True)
        self.report = RunReport(os.path.join(self.run_dir, "run_report.json"))
        self.spark: Optional[SparkSession] = None
        self.store: Optional[StoreManager] = None
        self.monitor: Optional[ResourceMonitor] = None
        self.registry = DocumentRegistry(config.resolved_store_dir())
        self.plan: Optional[ChangePlan] = None
        self.refined_dir = os.path.join(config.output_dir, "refined")
        self.raw_kg_dir = os.path.join(config.output_dir, "raw_kg")

    def materialize(self, df: DataFrame, name: str) -> DataFrame:
        path = os.path.join(self.run_dir, name)
        df.write.mode("overwrite").parquet(path)
        return self.spark.read.parquet(path)

    def ensure_sample(self) -> Dict[str, object]:
        sampler = WikipediaSampler(self.config)
        if self.config.reuse_existing_sample and os.path.exists(sampler.manifest_path):
            LOGGER.info(
                "Phase 1: Acquisition (0/4 Sampling) - Reusing existing sample at %s",
                sampler.sample_dir,
            )
            return read_json(sampler.manifest_path)
        LOGGER.info("Phase 1: Acquisition (0/4 Sampling) - Generating new data sample...")
        return sampler.run()

    def release_spark(self) -> None:
        if self.monitor is not None:
            self.monitor.detach()
        shutdown_spark(self.spark)
        self.spark = None
        if self.store is not None:
            self.store.spark = None

    def acquire_spark(self) -> None:
        self.spark = start_spark(self.config)
        if self.store is not None:
            self.store.spark = self.spark
        if self.monitor is not None:
            self.monitor.attach(self.spark)

    def run_nlp(self, to_process: DataFrame) -> Tuple[List[str], "NlpBatchManager"]:
        manager = NlpBatchManager(self.config, self.run_dir)
        plan = manager.prepare(self.spark, to_process)
        self.release_spark()
        try:
            paths = manager.run_batches(plan)
        finally:
            self.acquire_spark()
        return paths, manager
