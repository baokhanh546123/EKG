"""
Các stage của MapReduce, mỗi stage là một hàm thuần: RDD -> RDD.

  snapshot_data -> split -> map -> combine -> shuffle -> reduce -> collect

  key   = word
  value = tần số xuất hiện của word
"""
from __future__ import annotations

import os
import re

from models.dataclass import Config, PartitionStat
from optimization.optimization_ram import no_gc

TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")


# ============================================================ SNAPSHOT DATA
def snapshot_data(sc, cfg: Config):
    """Đọc dữ liệu nguồn, chia thành các input split (mỗi split = 1 map task)."""
    return sc.textFile(cfg.data_dir, minPartitions=cfg.input_splits)


# ============================================================ SPLIT
def tokenize(line: str) -> list[str]:
    return TOKEN.findall(line.lower())


def split_stage(lines):
    """line -> các word."""
    return lines.flatMap(tokenize)


# ============================================================ MAP
def _one(word: str):
    return word, 1


def map_stage(words):
    """word -> (word, 1)."""
    return words.map(_one)


# ============================================================ COMBINE
def sum_by_key(pairs):
    """Cộng value theo key trong 1 partition (dùng cho cả combine và reduce)."""
    acc: dict[str, int] = {}
    with no_gc():
        for key, value in pairs:
            acc[key] = acc.get(key, 0) + value
    return iter(acc.items())


def combine_stage(pairs):
    """Map-side combiner: cộng cục bộ trước khi shuffle để giảm dữ liệu qua mạng."""
    return pairs.mapPartitions(sum_by_key)


# ============================================================ SHUFFLE
def shuffle_stage(pairs, cfg: Config):
    """Phân phối lại theo partition = hash(word) % reducers: cùng key -> cùng reducer."""
    return pairs.partitionBy(cfg.reducers)


# ============================================================ REDUCE
def reduce_stage(shuffled):
    """Mỗi reducer cộng value của các key mà nó nhận được."""
    return shuffled.mapPartitions(sum_by_key, preservesPartitioning=True)


# ============================================================ COLLECT
def collect_stage(reduced) -> list[tuple[str, int]]:
    """Gom kết quả về driver, sắp xếp theo tần số giảm dần."""
    return sorted(reduced.collect(), key=lambda kv: (-kv[1], kv[0]))


# ============================================================ THỐNG KÊ PARTITION
def _peak_rss_mb() -> float:
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)   # Linux: đơn vị KB
    except ImportError:                                                              # Windows
        return 0.0


def _stats(idx, items):
    n = total = 0
    sample: list[str] = []
    for key, value in items:
        n += 1
        total += value
        if len(sample) < 3:
            sample.append(key)
    yield idx, os.getpid(), n, total, sample, _peak_rss_mb()


def partition_stats(rdd) -> list[PartitionStat]:
    rows = sorted(rdd.mapPartitionsWithIndex(_stats).collect())
    return [PartitionStat(*row) for row in rows]