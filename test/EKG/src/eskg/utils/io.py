"""Filesystem, JSON and parquet helpers."""

from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from typing import List

import pyarrow.parquet as pq


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha1_text(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()


def write_json(path: str, payload: object) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)


def read_json(path: str) -> object:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def path_exists_with_data(path: str) -> bool:
    return os.path.isdir(path) and os.path.exists(os.path.join(path, "_SUCCESS"))


def swap_directory(new_path: str, final_path: str) -> None:
    if os.path.exists(final_path):
        shutil.rmtree(final_path)
    os.replace(new_path, final_path)


def parquet_files(path: str) -> List[str]:
    return sorted(glob.glob(os.path.join(path, "*.parquet")))


def parquet_row_count(path: str) -> int:
    return sum(pq.ParquetFile(item).metadata.num_rows for item in parquet_files(path))


def parquet_columns(path: str) -> set:
    files = parquet_files(path)
    if not files:
        return set()
    return set(pq.ParquetFile(files[0]).schema_arrow.names)


def log_tail(path: str, max_lines: int = 15) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return "".join(handle.readlines()[-max_lines:])
    except OSError:
        return ""
