"""Random sampling of the Wikipedia dataset into parquet shards."""

from __future__ import annotations

import os
import shutil
from typing import Dict, Iterator, List, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from eskg.model.config import Config
from eskg.utils.deps import import_optional
from eskg.utils.io import read_json, utc_now_iso, write_json
from eskg.utils.log import LOGGER


class WikipediaSampler:
    def __init__(self, config: Config):
        self.config = config
        self.sample_dir = os.path.join(config.output_dir, "sample")
        self.manifest_path = os.path.join(config.output_dir, "sample_manifest.json")

    def _load_dataset(self, streaming: bool):
        datasets = import_optional("datasets", "loading wikimedia/wikipedia")
        kwargs = {"streaming": streaming, "split": "train"}
        if self.config.hf_token:
            kwargs["token"] = self.config.hf_token
        return datasets.load_dataset(self.config.dataset_name, self.config.dataset_config, **kwargs)

    @staticmethod
    def _normalize_record(record: Dict[str, object]) -> Dict[str, object]:
        return {
            "document_id": str(record.get("id", "") or "").strip(),
            "title": record.get("title") or "",
            "source_link": record.get("url") or "",
            "content": record.get("text") or "",
        }

    def _write_shards(self, records: Iterator[Dict[str, object]], stats: Dict[str, int]) -> int:
        if os.path.exists(self.sample_dir):
            shutil.rmtree(self.sample_dir)
        os.makedirs(self.sample_dir, exist_ok=True)
        buffer: List[Dict[str, object]] = []
        shard = 0
        written = 0
        seen_ids: set = set()
        for record in records:
            row = self._normalize_record(record)
            stats["records_read"] += 1
            if not row["document_id"]:
                stats["missing_id"] += 1
                continue
            if row["document_id"] in seen_ids:
                stats["duplicate_id"] += 1
                continue
            if not str(row["content"]).strip():
                stats["empty_content"] += 1
                continue
            seen_ids.add(row["document_id"])
            buffer.append(row)
            if len(buffer) >= self.config.write_batch_size:
                written += self._flush(buffer, shard)
                shard += 1
                buffer = []
        if buffer:
            written += self._flush(buffer, shard)
        return written

    def _flush(self, buffer: List[Dict[str, object]], shard: int) -> int:
        table = pa.Table.from_pylist(buffer)
        pq.write_table(
            table,
            os.path.join(self.sample_dir, f"part-{shard:05d}.parquet"),
            compression="snappy",
        )
        return len(buffer)

    def _sample_by_index(self, ds) -> Tuple[Iterator[Dict[str, object]], List[int], int, List[str]]:
        total_rows = len(ds)
        missing_ids: List[str] = []
        if self.config.sample_from_manifest:
            manifest = read_json(self.config.sample_from_manifest)
            wanted = [str(i) for i in manifest["document_ids"]]
            id_column = ds.data.column("id")
            mask = pc.is_in(id_column, value_set=pa.array(wanted, type=pa.string()))
            indices = np.flatnonzero(mask.to_numpy(zero_copy_only=False)).tolist()
            found = set(str(x) for x in ds.select(indices)["id"]) if indices else set()
            missing_ids = [i for i in wanted if i not in found]
        else:
            n = min(self.config.sample_size, total_rows)
            rng = np.random.default_rng(self.config.seed)
            indices = np.sort(rng.choice(total_rows, size=n, replace=False)).tolist()
        subset = ds.select(indices)

        def generator() -> Iterator[Dict[str, object]]:
            for batch in subset.iter(batch_size=self.config.write_batch_size):
                keys = list(batch.keys())
                for position in range(len(batch[keys[0]])):
                    yield {k: batch[k][position] for k in keys}

        return generator(), indices, total_rows, missing_ids

    def _sample_by_reservoir(self, ds) -> Tuple[Iterator[Dict[str, object]], int]:
        rng = np.random.default_rng(self.config.seed)
        reservoir: List[Dict[str, object]] = []
        n = self.config.sample_size
        seen = 0
        for record in ds:
            if len(reservoir) < n:
                reservoir.append(record)
            else:
                j = int(rng.integers(0, seen + 1))
                if j < n:
                    reservoir[j] = record
            seen += 1
        return iter(reservoir), seen

    def run(self) -> Dict[str, object]:
        cfg = self.config
        stats = {
            "records_read": 0,
            "missing_id": 0,
            "duplicate_id": 0,
            "empty_content": 0,
        }
        missing_ids: List[str] = []
        if cfg.sampling_mode == "index":
            ds = self._load_dataset(streaming=False)
            records, indices, total_rows, missing_ids = self._sample_by_index(ds)
            written = self._write_shards(records, stats)
            index_range = [int(indices[0]), int(indices[-1])] if indices else []
        else:
            if cfg.sample_from_manifest:
                raise ValueError("sample_from_manifest requires sampling_mode='index'")
            ds = self._load_dataset(streaming=True)
            records, total_rows = self._sample_by_reservoir(ds)
            written = self._write_shards(records, stats)
            index_range = []
        ids = self._collect_ids()
        manifest = {
            "created_at": utc_now_iso(),
            "dataset_name": cfg.dataset_name,
            "dataset_config": cfg.dataset_config,
            "sampling_mode": cfg.sampling_mode,
            "seed": cfg.seed,
            "requested_sample_size": cfg.sample_size,
            "from_manifest": cfg.sample_from_manifest,
            "total_rows_in_dataset": total_rows,
            "sampled_documents_written": written,
            "sampling_fraction": (written / total_rows) if total_rows else None,
            "sampling_fraction_percent": (100.0 * written / total_rows) if total_rows else None,
            "input_quality": stats,
            "missing_ids_from_source": missing_ids,
            "row_index_range": index_range,
            "document_ids": ids,
        }
        write_json(self.manifest_path, manifest)
        LOGGER.info(
            "Sampled %d of %d rows (%.4f%%)",
            written,
            total_rows,
            manifest["sampling_fraction_percent"] or 0.0,
        )
        return manifest

    def _collect_ids(self) -> List[str]:
        ids: List[str] = []
        for name in sorted(os.listdir(self.sample_dir)):
            if name.endswith(".parquet"):
                table = pq.read_table(os.path.join(self.sample_dir, name), columns=["document_id"])
                ids.extend(table.column("document_id").to_pylist())
        return ids
