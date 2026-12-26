"""Batch manager that runs the isolated Spark NLP worker process per batch."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from tqdm.auto import tqdm

from eskg.model.config import Config
from eskg.model.constants import NLP_REQUIRED_COLUMNS
from eskg.utils.io import (
    log_tail,
    parquet_columns,
    parquet_files,
    parquet_row_count,
    path_exists_with_data,
    read_json,
    sha1_text,
    utc_now_iso,
    write_json,
)
from eskg.utils.log import LOGGER


def default_worker_script() -> str:
    return str(Path(__file__).resolve().parents[2] / "workers" / "nlp_worker.py")


class NlpBatchManager:
    def __init__(self, config: Config, run_dir: str):
        self.config = config
        self.root = os.path.join(run_dir, "nlp_raw")
        self.input_dir = os.path.join(self.root, "nlp_input")
        self.log_dir = os.path.join(self.root, "worker_logs")
        self.state_path = os.path.join(self.root, "batch_state.json")
        self.worker_script = config.nlp_worker_script or default_worker_script()
        self.executed = 0
        self.skipped = 0

    def input_path(self, batch: int) -> str:
        return os.path.join(self.input_dir, f"batch_id={batch}")

    def output_path(self, batch: int) -> str:
        return os.path.join(self.root, f"batch={batch}")

    def _signature(self) -> str:
        cfg = self.config
        if not os.path.isfile(self.worker_script):
            raise FileNotFoundError(f"NLP worker script not found: {self.worker_script}")

        worker_hash = hashlib.sha256()
        with open(self.worker_script, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                worker_hash.update(chunk)

        def package_version(package: str) -> str:
            try:
                from importlib.metadata import version

                return version(package)
            except Exception:
                return "unknown"

        signature_data = {
            "signature_version": "nlp_batch_v5_pos",
            "worker_script_sha256": worker_hash.hexdigest(),
            "python_version": sys.version_info[:3],
            "pyspark_version": package_version("pyspark"),
            "spark_nlp_version": package_version("spark-nlp"),
            "ner_model": cfg.ner_model,
            "embeddings_model": cfg.embeddings_model,
            "pos_model": cfg.pos_model,
            "dep_model": cfg.dep_model,
            "output_schema_version": "ner_dep_v1",
        }

        serialized = json.dumps(
            signature_data,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def prepare(self, spark: SparkSession, documents: DataFrame) -> Dict[int, Dict[str, object]]:
        required_columns = {"document_id", "clean_content"}
        missing_columns = required_columns - set(documents.columns)
        if missing_columns:
            raise ValueError(f"NLP input is missing required columns: {sorted(missing_columns)}")

        source = documents.select(
            F.col("document_id").cast("string").alias("document_id"),
            F.col("clean_content").cast("string").alias("clean_content"),
        )

        invalid_rows = (
            source.filter(
                F.col("document_id").isNull()
                | (F.length(F.trim(F.col("document_id"))) == 0)
                | F.col("clean_content").isNull()
            )
            .limit(1)
            .count()
        )

        if invalid_rows > 0:
            raise ValueError("NLP input contains null/empty document_id or null clean_content")

        per_batch = int(getattr(self.config, "nlp_docs_per_batch", 0) or 0)
        if per_batch > 0:
            total_documents = source.count()
            batches = max(1, math.ceil(total_documents / per_batch))
        else:
            batches = max(1, int(self.config.nlp_doc_batches))

        if source.limit(1).count() == 0:
            LOGGER.warning("NLP input is empty. No batches will be created.")
            return {}

        os.makedirs(self.root, exist_ok=True)
        keyed = source.withColumn("batch_id", F.pmod(F.hash(F.col("document_id")), F.lit(batches)))
        LOGGER.info(
            "Preparing NLP input: %d target batches, docs_per_batch=%d",
            batches,
            per_batch,
        )

        (keyed.repartition("batch_id").write.mode("overwrite").partitionBy("batch_id").parquet(self.input_dir))

        stored = spark.read.parquet(self.input_dir)
        canonical_content = F.concat(
            F.length("document_id").cast("string"),
            F.lit(":"),
            F.col("document_id"),
            F.length("clean_content").cast("string"),
            F.lit(":"),
            F.col("clean_content"),
        )

        fingerprint_df = (
            stored.withColumn("_row_fingerprint", F.sha2(canonical_content, 256))
            .withColumn("_row_hash", F.xxhash64(F.col("_row_fingerprint")))
            .groupBy("batch_id")
            .agg(
                F.count("*").alias("rows"),
                F.min("_row_fingerprint").alias("min_hash"),
                F.max("_row_fingerprint").alias("max_hash"),
                F.sum(F.col("_row_hash").cast("decimal(38,0)")).alias("hash_sum"),
            )
        )

        signature = self._signature()
        rows = fingerprint_df.collect()
        plan: Dict[int, Dict[str, object]] = {}

        for row in rows:
            batch_id = int(row["batch_id"])
            row_count = int(row["rows"])
            fingerprint_data = {
                "batch_id": batch_id,
                "rows": row_count,
                "min_hash": row["min_hash"],
                "max_hash": row["max_hash"],
                "hash_sum": str(row["hash_sum"]),
                "signature": signature,
            }
            serialized = json.dumps(fingerprint_data, sort_keys=True, separators=(",", ":"))
            plan[batch_id] = {
                "rows": row_count,
                "fingerprint": sha1_text(serialized),
            }

        total_rows = sum(int(info["rows"]) for info in plan.values())
        LOGGER.info(
            "NLP input prepared successfully: %d batches, %d documents",
            len(plan),
            total_rows,
        )
        for batch_id, info in sorted(plan.items()):
            LOGGER.info("NLP batch prepared: id=%d, documents=%d", batch_id, info["rows"])
        return plan

    def _load_state(self) -> Dict[str, Dict[str, object]]:
        if not os.path.exists(self.state_path):
            return {}
        try:
            return read_json(self.state_path)
        except Exception:
            return {}

    def _validate(self, path: str, expected_rows: int) -> Optional[str]:
        if not path_exists_with_data(path):
            return "missing _SUCCESS marker"
        if not parquet_files(path):
            return "no parquet files"
        try:
            rows = parquet_row_count(path)
            columns = parquet_columns(path)
        except Exception as exc:
            return f"unreadable parquet: {exc}"
        if rows != expected_rows:
            return f"row count {rows} differs from input {expected_rows}"
        required = set(NLP_REQUIRED_COLUMNS)
        missing = required - columns
        if missing:
            return "missing columns: " + ", ".join(sorted(missing))
        return None

    @staticmethod
    def _kill(process: subprocess.Popen) -> None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except Exception:
            process.kill()
        process.wait()

    def _launch(self, batch: int, output: str, attempt: int) -> Tuple[int, str]:
        cfg = self.config
        os.makedirs(self.log_dir, exist_ok=True)
        command = [
            sys.executable,
            self.worker_script,
            "--input",
            self.input_path(batch),
            "--output",
            output,
            "--driver-memory",
            cfg.nlp_worker_memory or cfg.driver_memory,
            "--cores",
            str(getattr(cfg, "nlp_worker_cores", "2")),
            "--embeddings-model",
            cfg.embeddings_model,
            "--ner-model",
            cfg.ner_model,
            "--pos-model",
            cfg.pos_model,
            "--dep-model",
            cfg.dep_model,
        ]
        env = os.environ.copy()
        log_path = os.path.join(self.log_dir, f"batch={batch}.attempt={attempt}.log")
        timeout = cfg.nlp_worker_timeout if cfg.nlp_worker_timeout > 0 else None
        with open(log_path, "wb") as log:
            process = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            try:
                return process.wait(timeout=timeout), log_path
            except subprocess.TimeoutExpired:
                self._kill(process)
                return -9, log_path
            except BaseException:
                self._kill(process)
                raise

    def _is_done(self, state: Dict[str, Dict[str, object]], batch: int, info: Dict[str, object]) -> bool:
        entry = state.get(str(batch))
        if not entry or entry.get("fingerprint") != info["fingerprint"]:
            return False
        return self._validate(self.output_path(batch), int(info["rows"])) is None

    def _run_one(self, batch: int, info: Dict[str, object], position: int, total: int) -> None:
        final = self.output_path(batch)
        temporary = final + ".tmp"
        attempts = self.config.nlp_worker_retries + 1
        problem = "not started"
        for attempt in range(1, attempts + 1):
            shutil.rmtree(temporary, ignore_errors=True)
            shutil.rmtree(final, ignore_errors=True)
            LOGGER.info(
                "NLP batch %d/%d (id %d) worker start, attempt %d/%d",
                position,
                total,
                batch,
                attempt,
                attempts,
            )
            code, log_path = self._launch(batch, temporary, attempt)
            if code != 0:
                problem = f"worker exit code {code}"
            else:
                found = self._validate(temporary, int(info["rows"]))
                if found is None:
                    os.replace(temporary, final)
                    LOGGER.info("NLP batch %d/%d (id %d) validated", position, total, batch)
                    return
                problem = found
            LOGGER.error(
                "NLP batch %d (attempt %d) rejected: %s\n%s",
                batch,
                attempt,
                problem,
                log_tail(log_path),
            )
            shutil.rmtree(temporary, ignore_errors=True)
        raise RuntimeError(f"NLP batch {batch} failed after {attempts} attempt(s): {problem}")

    def run_batches(self, plan: Dict[int, Dict[str, object]]) -> List[str]:
        cfg = self.config
        state = self._load_state() if cfg.resume_nlp_batches else {}
        total = len(plan)
        paths: List[str] = []
        pbar = tqdm(
            total=total,
            desc="  └─ NLP Worker Batches",
            unit="batch",
            file=sys.stdout,
            dynamic_ncols=True,
        )
        try:
            for position, batch in enumerate(sorted(plan), start=1):
                info = plan[batch]
                pbar.set_postfix(batch_id=batch, rows=info["rows"], refresh=False)
                if cfg.resume_nlp_batches and self._is_done(state, batch, info):
                    LOGGER.info(
                        "NLP batch %d/%d (id %d) already valid, skipping",
                        position,
                        total,
                        batch,
                    )
                    self.skipped += 1
                    paths.append(self.output_path(batch))
                    pbar.update(1)
                    continue
                started = time.time()
                self._run_one(batch, info, position, total)
                state[str(batch)] = {
                    "fingerprint": info["fingerprint"],
                    "rows": info["rows"],
                    "seconds": round(time.time() - started, 1),
                    "finished_at": utc_now_iso(),
                }
                write_json(self.state_path, state)
                self.executed += 1
                paths.append(self.output_path(batch))
                pbar.update(1)
        finally:
            pbar.close()
        return paths


def flatten_nlp(nlp_df: DataFrame, save_tokens: bool = True) -> Tuple[DataFrame, DataFrame, Optional[DataFrame]]:
    sentences = nlp_df.select("document_id", F.explode("sentences").alias("s")).select(
        "document_id",
        F.col("s.sentence_id").alias("sentence_id"),
        F.col("s.begin").alias("begin"),
        F.col("s.end").alias("end"),
        F.col("s.text").alias("text"),
    )
    mentions = (
        nlp_df.select("document_id", F.explode("mentions").alias("m"))
        .select(
            "document_id",
            F.col("m.sentence_id").alias("sentence_id"),
            F.col("m.begin").alias("begin"),
            F.col("m.end").alias("end"),
            F.col("m.text").alias("text"),
            F.col("m.label").alias("label"),
            F.col("m.confidence").alias("confidence"),
            F.col("m.token_indices").alias("token_indices"),
        )
        .filter(F.col("text").isNotNull() & F.col("label").isNotNull())
        .withColumn(
            "mention_id",
            F.sha1(
                F.concat_ws(
                    "|",
                    "document_id",
                    F.col("begin").cast("string"),
                    F.col("end").cast("string"),
                    "label",
                )
            ),
        )
    )
    tokens = None
    if "tokens" in nlp_df.columns:
        tokens = nlp_df.select("document_id", F.explode("tokens").alias("t")).select(
            "document_id",
            F.col("t.sentence_id").alias("sentence_id"),
            F.col("t.token_idx").alias("token_idx"),
            F.col("t.begin").alias("begin"),
            F.col("t.end").alias("end"),
            F.col("t.text").alias("text"),
            F.col("t.pos").alias("pos"),
            F.col("t.head").alias("head"),
        )
    return sentences, mentions, tokens
