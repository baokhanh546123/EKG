"""Document registry and change planning."""

from __future__ import annotations

import os
import time
from typing import Dict, Iterable, Tuple

import pandas as pd

from eskg.model.change_plan import ChangePlan
from eskg.model.schemas import REGISTRY_COLUMNS
from eskg.utils.log import LOGGER


class DocumentRegistry:
    def __init__(self, store_dir: str):
        self.path = os.path.join(store_dir, "registry.parquet")

    def load(self) -> pd.DataFrame:
        LOGGER.info("DocumentRegistry: Loading registry from %s", self.path)
        if os.path.exists(self.path):
            df = pd.read_parquet(self.path)
            LOGGER.info("DocumentRegistry: Loaded %d existing registry records", len(df))
            return df
        LOGGER.info("DocumentRegistry: No existing registry found, initiating fresh registry layout")
        return pd.DataFrame({column: pd.Series(dtype="object") for column in REGISTRY_COLUMNS}).astype(
            {"version_count": "float64"}
        )

    def save(self, registry: pd.DataFrame) -> None:
        LOGGER.info(
            "DocumentRegistry: Saving registry containing %d records to %s",
            len(registry),
            self.path,
        )
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        registry.to_parquet(self.path, index=False)
        LOGGER.info("DocumentRegistry: Registry saved successfully")

    def plan(
        self,
        registry: pd.DataFrame,
        current: pd.DataFrame,
        sample_ids: Iterable[str],
        missing_ids: Iterable[str],
        snapshot_id: str,
        fingerprint: str,
        removal_on_missing: bool,
    ) -> Tuple[ChangePlan, pd.DataFrame]:
        LOGGER.info("DocumentRegistry: Commencing evolution change analysis planning...")
        t0 = time.perf_counter()
        plan = ChangePlan()
        reg = registry.set_index("document_id", drop=False) if len(registry) else registry.copy()
        known = set(reg.index) if len(reg) else set()
        current_ids = set(current["document_id"])
        rows: Dict[str, Dict[str, object]] = {r["document_id"]: dict(r) for r in registry.to_dict("records")}

        for record in current.to_dict("records"):
            doc_id = record["document_id"]
            if doc_id not in known:
                plan.new_ids.append(doc_id)
                rows[doc_id] = {
                    "document_id": doc_id,
                    "title": record["title"],
                    "source_link": record["source_link"],
                    "content_hash": record["content_hash"],
                    "pipeline_fingerprint": fingerprint,
                    "status": "active",
                    "first_seen_snapshot": snapshot_id,
                    "last_seen_snapshot": snapshot_id,
                    "last_changed_snapshot": snapshot_id,
                    "version_count": 1,
                    "removed_in_snapshot": None,
                    "removal_reason": None,
                }
                continue
            existing = rows[doc_id]
            if existing["status"] != "active":
                plan.reactivated_ids.append(doc_id)
                existing.update(
                    status="active",
                    content_hash=record["content_hash"],
                    pipeline_fingerprint=fingerprint,
                    last_seen_snapshot=snapshot_id,
                    last_changed_snapshot=snapshot_id,
                    version_count=int(existing["version_count"] or 0) + 1,
                    removed_in_snapshot=None,
                    removal_reason=None,
                )
            elif existing["content_hash"] != record["content_hash"]:
                plan.changed_ids.append(doc_id)
                existing.update(
                    title=record["title"],
                    source_link=record["source_link"],
                    content_hash=record["content_hash"],
                    pipeline_fingerprint=fingerprint,
                    last_seen_snapshot=snapshot_id,
                    last_changed_snapshot=snapshot_id,
                    version_count=int(existing["version_count"] or 0) + 1,
                )
            elif existing["pipeline_fingerprint"] != fingerprint:
                plan.reprocess_ids.append(doc_id)
                existing.update(pipeline_fingerprint=fingerprint, last_seen_snapshot=snapshot_id)
            else:
                plan.unchanged_ids.append(doc_id)
                existing.update(last_seen_snapshot=snapshot_id)

        sample_set = set(sample_ids)
        missing_set = set(missing_ids) if removal_on_missing else set()
        for doc_id, existing in rows.items():
            if existing["status"] != "active" or doc_id in current_ids:
                continue
            if doc_id in missing_set:
                reason = "deleted_from_source"
            elif doc_id in sample_set:
                reason = "excluded_by_quality_filter"
            else:
                continue
            plan.removed_ids.append(doc_id)
            plan.removal_reasons[doc_id] = reason
            existing.update(status="removed", removed_in_snapshot=snapshot_id, removal_reason=reason)

        updated = pd.DataFrame.from_records(list(rows.values()), columns=REGISTRY_COLUMNS) if rows else registry
        LOGGER.info(
            "DocumentRegistry: Plan finalized in %.4f seconds. Summary: %s",
            time.perf_counter() - t0,
            plan.summary(),
        )
        return plan, updated
