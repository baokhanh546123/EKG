"""Process memory and JVM garbage collection monitor."""

from __future__ import annotations

import os
import threading
import time
from typing import Dict, Optional, Tuple

from pyspark.sql import SparkSession

from eskg.utils.log import LOGGER


class ResourceMonitor:
    def __init__(self, spark: Optional[SparkSession] = None, interval: float = 0.5):
        self.spark = spark
        self.interval = interval
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.peak_total_mb = 0.0
        self.start_total_mb = 0.0
        self.end_total_mb = 0.0
        self.gc_before: Dict[str, Dict[str, int]] = {}
        self.gc_after: Dict[str, Dict[str, int]] = {}
        self.gc_time_acc = 0
        self.gc_count_acc = 0
        self.available = True
        try:
            import psutil

            self.psutil = psutil
            self.process = psutil.Process(os.getpid())
        except ImportError:
            self.psutil = None
            self.process = None
            self.available = False

    def _total_rss_mb(self) -> float:
        if not self.available:
            return 0.0
        total = 0
        try:
            procs = [self.process] + self.process.children(recursive=True)
        except self.psutil.Error:
            return 0.0
        for proc in procs:
            try:
                total += proc.memory_info().rss
            except self.psutil.Error:
                continue
        return total / (1024 * 1024)

    def _jvm_gc(self) -> Dict[str, Dict[str, int]]:
        result: Dict[str, Dict[str, int]] = {}
        if self.spark is None:
            return result
        try:
            management = self.spark.sparkContext._jvm.java.lang.management.ManagementFactory
            iterator = management.getGarbageCollectorMXBeans().iterator()
            while iterator.hasNext():
                bean = iterator.next()
                result[str(bean.getName())] = {
                    "time_ms": max(int(bean.getCollectionTime()), 0),
                    "count": max(int(bean.getCollectionCount()), 0),
                }
        except Exception as exc:
            LOGGER.warning("Cannot read JVM GC metrics: %s", exc)
        return result

    def _loop(self) -> None:
        while self.running:
            self.peak_total_mb = max(self.peak_total_mb, self._total_rss_mb())
            time.sleep(self.interval)

    def start(self) -> None:
        self.gc_before = self._jvm_gc()
        self.start_total_mb = self._total_rss_mb()
        self.peak_total_mb = self.start_total_mb
        self.running = True
        if self.available:
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()

    def _gc_delta(self) -> Tuple[int, int]:
        self.gc_after = self._jvm_gc()
        gc_time = 0
        gc_count = 0
        for name in set(self.gc_before) | set(self.gc_after):
            before = self.gc_before.get(name, {"time_ms": 0, "count": 0})
            after = self.gc_after.get(name, {"time_ms": 0, "count": 0})
            gc_time += max(after["time_ms"] - before["time_ms"], 0)
            gc_count += max(after["count"] - before["count"], 0)
        return gc_time, gc_count

    def detach(self) -> None:
        gc_time, gc_count = self._gc_delta()
        self.gc_time_acc += gc_time
        self.gc_count_acc += gc_count
        self.spark = None
        self.gc_before = {}

    def attach(self, spark: SparkSession) -> None:
        self.spark = spark
        self.gc_before = self._jvm_gc()

    def stop(self) -> Dict[str, object]:
        self.running = False
        if self.thread is not None:
            self.thread.join()
        self.end_total_mb = self._total_rss_mb()
        self.peak_total_mb = max(self.peak_total_mb, self.end_total_mb)
        delta_time, delta_count = self._gc_delta()
        gc_time = self.gc_time_acc + delta_time
        gc_count = self.gc_count_acc + delta_count
        return {
            "psutil_available": self.available,
            "rss_start_mb": round(self.start_total_mb, 2),
            "rss_end_mb": round(self.end_total_mb, 2),
            "peak_rss_mb": round(self.peak_total_mb, 2),
            "jvm_gc_time_ms": gc_time,
            "jvm_gc_count": gc_count,
        }
