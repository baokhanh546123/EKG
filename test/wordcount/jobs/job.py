"""
Job WordCount: ghép các task thành pipeline, chạy trên Spark standalone cluster.

    python -m jobs.job [--data-dir DIR] [--output-dir DIR] [--reducers N] [--splits N]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import tempfile
import time
import urllib.request
import zipfile
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

from pyspark import SparkConf, SparkContext

from models.dataclass import PROJECT_DIR, Config, ExecutorStat, JobResult, StageStat
from optimization.optimization_ram import persist, release, spark_memory_conf
from tasks import task

WORKER_PACKAGES = ("models", "tasks", "optimization")


def _open_output(path: Path):
    """Xóa file cũ rồi tạo mới: file cũ có thể thuộc user khác (host), uid 185 không ghi đè được."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    return open(path, "w", encoding="utf-8")


class WordCountJob:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    # ------------------------------------------------------------ configure
    def configure(self) -> SparkContext:
        os.environ.setdefault("PYSPARK_PYTHON", sys.executable)   # worker dùng cùng interpreter với driver
        conf = (
            SparkConf()
            .setAppName("WordCount")
            .setMaster(self.cfg.master)
            .set("spark.driver.host", self.cfg.driver_host)
            .set("spark.cores.max", str(self.cfg.max_cores))
            .set("spark.ui.showConsoleProgress", "false")
            .set("spark.executorEnv.PYTHONHASHSEED", "0")         # hash(str) giống nhau trên mọi worker
            .setAll(list(spark_memory_conf(self.cfg).items()))
        )
        sc = SparkContext(conf=conf)
        sc.setLogLevel("ERROR")
        sc.addPyFile(self._bundle_modules())                      # để worker import được tasks/models/...
        return sc

    @staticmethod
    def _bundle_modules() -> str:
        path = Path(tempfile.gettempdir()) / "wordcount_modules.zip"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for pkg in WORKER_PACKAGES:
                for f in (PROJECT_DIR / pkg).glob("*.py"):
                    z.write(f, f"{pkg}/{f.name}")
        return str(path)

    # ------------------------------------------------------------ pipeline
    def run(self) -> JobResult:
        cfg = self.cfg
        sc = self.configure()
        try:
            t0 = time.time()
            lines = task.snapshot_data(sc, cfg)
            stages = [StageStat("snapshot", lines.getNumPartitions(), "input split")]

            # --- split + map + combine
            combined = persist(task.combine_stage(task.map_stage(task.split_stage(lines))))
            combined_rows = task.partition_stats(combined)
            total_words = sum(p.total for p in combined_rows)
            n_combined = sum(p.records for p in combined_rows)
            peak_rss = max(p.peak_rss_mb for p in combined_rows)
            stages.append(StageStat("split+map", total_words, "cặp (word,1) = tổng số từ"))
            stages.append(StageStat("combine", n_combined, "split -> map -> combine"))

            # --- shuffle
            shuffled = persist(task.shuffle_stage(combined, cfg))
            shuffle_rows = task.partition_stats(shuffled)
            release(combined)
            stages.append(StageStat("shuffle", sum(p.records for p in shuffle_rows), f"hash(word) % {cfg.reducers}"))

            # --- reduce
            reduced = persist(task.reduce_stage(shuffled))
            reduce_rows = task.partition_stats(reduced)
            release(shuffled)
            stages.append(StageStat("reduce", sum(p.records for p in reduce_rows), "số hash key"))

            # --- collect
            result = task.collect_stage(reduced)
            release(reduced)
            self.save_csv(result)
            stages.append(StageStat("collect", len(result), str(cfg.csv_path)))

            ok = self.verify(result)
            elapsed = time.time() - t0
            job = JobResult(
                distinct_keys=len(result), total_words=sum(c for _, c in result),
                verified=ok, elapsed_s=round(elapsed, 2), peak_python_rss_mb=peak_rss, stages=stages,
                shuffle_partitions=shuffle_rows, reduce_partitions=reduce_rows,
                executors=self.executor_stats(sc), top=result[:cfg.top_n], csv_path=str(cfg.csv_path),
            )
            self.save_summary(job)
            return job
        finally:
            sc.stop()

    # ------------------------------------------------------------ output / verify / metrics
    def save_csv(self, result) -> None:
        with _open_output(self.cfg.csv_path) as f:
            f.write("word,frequency\n")
            f.writelines(f"{w},{c}\n" for w, c in result)

    def save_summary(self, job: JobResult) -> None:
        with _open_output(self.cfg.summary_path) as f:
            json.dump(asdict(job), f, ensure_ascii=False, indent=2)

    def verify(self, result) -> bool:
        """Đối chiếu với Counter() Python thuần chạy trên cùng dữ liệu."""
        ref: Counter = Counter()
        for path in glob.glob(os.path.join(self.cfg.data_dir, "*")):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    ref.update(task.tokenize(line))
        return dict(result) == dict(ref)

    @staticmethod
    def executor_stats(sc) -> list[ExecutorStat]:
        try:
            url = f"{sc.uiWebUrl}/api/v1/applications/{sc.applicationId}/executors"
            data = json.load(urllib.request.urlopen(url, timeout=5))
        except Exception:
            return []
        out = []
        for e in data:
            if e["id"] == "driver":
                continue
            out.append(ExecutorStat(
                id=e["id"], host_port=e["hostPort"], tasks=e["completedTasks"],
                gc_time_ms=e["totalGCTime"], shuffle_read=e["totalShuffleRead"],
                shuffle_write=e["totalShuffleWrite"],
            ))
        return out


# ============================================================ báo cáo
def print_report(job: JobResult) -> None:
    line = "=" * 72
    print(f"\n{line}\nWORDCOUNT (Spark thuần)\n{line}")
    for s in job.stages:
        print(f"[{s.name.upper():<9}] {s.records:>8}  {s.note}")
    for title, rows in (("SHUFFLE", job.shuffle_partitions), ("REDUCE", job.reduce_partitions)):
        print(f"\n[{title}] mỗi partition")
        for p in rows:
            print(f"   partition {p.partition}: pid={p.pid:<6} {p.records:>6} key | tổng value={p.total:>6} | mẫu={p.sample}")
    print(f"\n[RESULT] số hash key = {job.distinct_keys} | tổng value = {job.total_words}")
    for w, c in job.top:
        print(f"   {w:<14} {c}")
    print(f"\n[VERIFY] khớp Counter() Python thuần: {job.verified}")
    print("[EXECUTORS]")
    for e in job.executors:
        print(f"   executor {e.id} @ {e.host_port}: tasks={e.tasks} gc={e.gc_time_ms}ms "
              f"shuffleR/W={e.shuffle_read}/{e.shuffle_write}B")
    print(f"\nPython worker peak RSS: {job.peak_python_rss_mb} MB | thời gian pipeline: {job.elapsed_s}s\n{line}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="WordCount MapReduce trên Spark")
    ap.add_argument("--data-dir")
    ap.add_argument("--output-dir")
    ap.add_argument("--reducers", type=int)
    ap.add_argument("--splits", type=int)
    args = ap.parse_args(argv)

    cfg = Config()
    overrides = {k: v for k, v in {
        "data_dir": args.data_dir, "output_dir": args.output_dir,
        "reducers": args.reducers, "input_splits": args.splits,
    }.items() if v is not None}
    cfg = replace(cfg, **overrides)

    job = WordCountJob(cfg).run()
    print_report(job)
    return 0 if job.verified else 1


if __name__ == "__main__":
    raise SystemExit(main())