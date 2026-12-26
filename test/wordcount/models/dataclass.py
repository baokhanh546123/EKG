"""Các dataclass dùng chung cho job, task và báo cáo."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Config:
    master: str = field(default_factory=lambda: os.getenv("SPARK_MASTER_URL", "spark://127.0.0.1:7077"))
    secret: str = field(default_factory=lambda: os.environ["SPARK_AUTH_SECRET"])
    driver_host: str = field(default_factory=lambda: os.getenv("SPARK_DRIVER_HOST", "127.0.0.1"))
    data_dir: str = str(PROJECT_DIR / "data")
    output_dir: str = str(PROJECT_DIR / "output")
    executor_memory: str = "768m"                # heap JVM của executor
    python_memory: str = "256m"                  # giới hạn Python worker
    max_cores: int = 2
    input_splits: int = 4                        # số map task tối thiểu
    reducers: int = 2                            # số partition sau shuffle (= số worker)
    top_n: int = 20

    @property
    def csv_path(self) -> Path:
        return Path(self.output_dir) / "wordcount.csv"

    @property
    def summary_path(self) -> Path:
        return Path(self.output_dir) / "summary.json"


@dataclass
class PartitionStat:
    partition: int
    pid: int
    records: int            # số cặp (key, value) trong partition
    total: int              # tổng value
    sample: list[str]       # vài key mẫu
    peak_rss_mb: float = 0.0  # RSS đỉnh của Python worker (MB)


@dataclass
class StageStat:
    name: str
    records: int
    note: str = ""


@dataclass
class ExecutorStat:
    id: str
    host_port: str
    tasks: int
    gc_time_ms: int
    shuffle_read: int
    shuffle_write: int


@dataclass
class JobResult:
    distinct_keys: int
    total_words: int
    verified: bool
    elapsed_s: float
    peak_python_rss_mb: float = 0.0
    stages: list[StageStat] = field(default_factory=list)
    shuffle_partitions: list[PartitionStat] = field(default_factory=list)
    reduce_partitions: list[PartitionStat] = field(default_factory=list)
    executors: list[ExecutorStat] = field(default_factory=list)
    top: list[tuple[str, int]] = field(default_factory=list)
    csv_path: str = ""