"""
Tối ưu RAM cho cluster giới hạn bộ nhớ:
  1. spark_memory_conf : chia RAM container giữa heap JVM / Python worker / GC
  2. persist / release : cache MEMORY_AND_DISK và unpersist ngay khi hết dùng
  3. no_gc             : tắt cyclic-GC của Python trong hot loop (không có vòng tham chiếu)
"""
from __future__ import annotations

import gc
from contextlib import contextmanager

from pyspark import StorageLevel


# ------------------------------------------------------------------ 1. cấu hình RAM
def spark_memory_conf(cfg) -> dict[str, str]:
    return {
        "spark.executor.memory": cfg.executor_memory,
        "spark.executor.pyspark.memory": cfg.python_memory,
        "spark.executor.extraJavaOptions": "-XX:+UseParallelGC",   # GC ưu tiên throughput cho batch job
        "spark.memory.fraction": "0.6",
        "spark.rdd.compress": "true",
        "spark.python.worker.reuse": "true",
    }


# ------------------------------------------------------------------ 2. cache
def persist(rdd):
    """Thiếu RAM thì tràn xuống đĩa thay vì OOM hoặc tính lại."""
    return rdd.persist(StorageLevel.MEMORY_AND_DISK)


def release(*rdds) -> None:
    for rdd in rdds:
        rdd.unpersist()


# ------------------------------------------------------------------ 3. GC của Python
@contextmanager
def no_gc():
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()