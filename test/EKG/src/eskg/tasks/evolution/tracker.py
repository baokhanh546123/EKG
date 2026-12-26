"""Interval history and changelog for entities, triples and conflicts."""

from __future__ import annotations

import os
from typing import Tuple

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from eskg.model.change_plan import ChangePlan
from eskg.model.schemas import CHANGELOG_SCHEMA
from eskg.tasks.evolution.store import StoreManager
from eskg.utils.io import utc_now_iso
from eskg.utils.log import LOGGER


class EvolutionTracker:
    def __init__(self, spark: SparkSession, store: StoreManager, snapshot_id: str):
        self.spark = spark
        self.store = store
        self.snapshot_id = snapshot_id
        self.recorded_at = utc_now_iso()

    def previous_canonical_entities(self) -> set:
        LOGGER.info("EvolutionTracker: Fetching previously identified active canonical entities...")
        history = self.store.read("history_entities")
        if history is None:
            LOGGER.info("EvolutionTracker: No historical entities database detected")
            return set()
        active = history.filter(F.col("status") == "active").select("entity_id").collect()
        LOGGER.info(
            "EvolutionTracker: Retrieved %d previous active canonical entities from history",
            len(active),
        )
        return {r["entity_id"] for r in active}

    def document_events(self, plan: ChangePlan) -> DataFrame:
        LOGGER.info("EvolutionTracker: Formulating change tracking events for active sample subset...")
        rows = []
        for doc_id in plan.new_ids:
            rows.append((self.snapshot_id, "document", doc_id, "added", None, self.recorded_at))
        for doc_id in plan.changed_ids:
            rows.append(
                (
                    self.snapshot_id,
                    "document",
                    doc_id,
                    "content_changed",
                    None,
                    self.recorded_at,
                )
            )
        for doc_id in plan.reprocess_ids:
            rows.append(
                (
                    self.snapshot_id,
                    "document",
                    doc_id,
                    "reprocessed_pipeline_changed",
                    None,
                    self.recorded_at,
                )
            )
        for doc_id in plan.reactivated_ids:
            rows.append(
                (
                    self.snapshot_id,
                    "document",
                    doc_id,
                    "reactivated",
                    None,
                    self.recorded_at,
                )
            )
        for doc_id in plan.removed_ids:
            rows.append(
                (
                    self.snapshot_id,
                    "document",
                    doc_id,
                    "removed",
                    plan.removal_reasons.get(doc_id),
                    self.recorded_at,
                )
            )
        LOGGER.info("EvolutionTracker: Generated %d document event log records", len(rows))
        return self.spark.createDataFrame(rows, CHANGELOG_SCHEMA)

    def persist_events(self, events: DataFrame, kind: str) -> int:
        path = os.path.join(
            self.store.store_dir,
            "changelog",
            f"snapshot={self.snapshot_id}",
            f"kind={kind}",
        )
        LOGGER.info("EvolutionTracker: Persisting changelog segment '%s' in %s", kind, path)
        events.write.mode("overwrite").parquet(path)
        count = int(self.spark.read.parquet(path).count())
        LOGGER.info("EvolutionTracker: Logged and verified %d '%s' event lines", count, kind)
        return count

    def update_triples(self, current: DataFrame) -> Tuple[DataFrame, int]:
        LOGGER.info("EvolutionTracker: Aligning state changes and historical timeline for semantic triples...")
        snapshot = self.snapshot_id
        keep_columns = [
            "triple_id",
            "subject_id",
            "subject_name",
            "predicate",
            "object_id",
            "object_name",
            "evidence_hash",
            "evidence_count",
            "document_support",
            "max_sequence_probability",
            "conflict_flag",
        ]
        new = current.select(*keep_columns)
        previous = self.store.read("history_triples")
        if previous is None:
            LOGGER.info("EvolutionTracker: No historical triples found. Executing fresh history setup...")
            opened = (
                new.withColumn("status", F.lit("active"))
                .withColumn("valid_from", F.lit(snapshot))
                .withColumn("valid_to", F.lit(None).cast("string"))
                .withColumn("first_seen_snapshot", F.lit(snapshot))
                .withColumn("last_updated_snapshot", F.lit(snapshot))
                .withColumn("version", F.lit(1))
                .withColumn("deactivation_reason", F.lit(None).cast("string"))
            )
            events = opened.select(
                F.lit(snapshot).alias("snapshot_id"),
                F.lit("triple").alias("object_type"),
                F.col("triple_id").alias("object_id"),
                F.lit("added").alias("change_type"),
                F.col("predicate").alias("detail"),
                F.lit(self.recorded_at).alias("recorded_at"),
            )
            count = self.persist_events(events, "triples")
            return self.store.replace_table("history_triples", opened), count

        open_prev = previous.filter(F.col("valid_to").isNull())
        closed_prev = previous.filter(F.col("valid_to").isNotNull())
        h = open_prev.alias("h")
        n = new.alias("n")
        joined = h.join(n, F.col("h.triple_id") == F.col("n.triple_id"), "full_outer")
        both = F.col("h.triple_id").isNotNull() & F.col("n.triple_id").isNotNull()
        only_new = F.col("h.triple_id").isNull()
        only_old = F.col("n.triple_id").isNull()
        changed = both & (
            (F.col("h.evidence_hash") != F.col("n.evidence_hash"))
            | (F.col("h.conflict_flag") != F.col("n.conflict_flag"))
        )
        reactivated_ids = closed_prev.select(F.col("triple_id").alias("closed_id")).distinct()
        kept_open = joined.filter(both).select(
            F.col("n.triple_id").alias("triple_id"),
            F.col("n.subject_id").alias("subject_id"),
            F.col("n.subject_name").alias("subject_name"),
            F.col("n.predicate").alias("predicate"),
            F.col("n.object_id").alias("object_id"),
            F.col("n.object_name").alias("object_name"),
            F.col("n.evidence_hash").alias("evidence_hash"),
            F.col("n.evidence_count").alias("evidence_count"),
            F.col("n.document_support").alias("document_support"),
            F.col("n.max_sequence_probability").alias("max_sequence_probability"),
            F.col("n.conflict_flag").alias("conflict_flag"),
            F.lit("active").alias("status"),
            F.col("h.valid_from").alias("valid_from"),
            F.lit(None).cast("string").alias("valid_to"),
            F.col("h.first_seen_snapshot").alias("first_seen_snapshot"),
            F.when(changed, F.lit(snapshot)).otherwise(F.col("h.last_updated_snapshot")).alias("last_updated_snapshot"),
            F.when(changed, F.col("h.version") + 1).otherwise(F.col("h.version")).alias("version"),
            F.lit(None).cast("string").alias("deactivation_reason"),
        )
        added_open = (
            joined.filter(only_new)
            .select("n.*")
            .withColumn("status", F.lit("active"))
            .withColumn("valid_from", F.lit(snapshot))
            .withColumn("valid_to", F.lit(None).cast("string"))
            .withColumn("last_updated_snapshot", F.lit(snapshot))
            .withColumn("version", F.lit(1))
            .withColumn("deactivation_reason", F.lit(None).cast("string"))
            .join(
                previous.groupBy("triple_id").agg(F.min("first_seen_snapshot").alias("_first")),
                "triple_id",
                "left",
            )
            .withColumn("first_seen_snapshot", F.coalesce(F.col("_first"), F.lit(snapshot)))
            .drop("_first")
        )
        closed_now = (
            joined.filter(only_old)
            .select("h.*")
            .withColumn("status", F.lit("inactive"))
            .withColumn("valid_to", F.lit(snapshot))
            .withColumn("last_updated_snapshot", F.lit(snapshot))
            .withColumn("deactivation_reason", F.lit("no_supporting_evidence_in_snapshot"))
        )
        columns = kept_open.columns
        combined = (
            closed_prev.select(*columns)
            .unionByName(closed_now.select(*columns))
            .unionByName(kept_open.select(*columns))
            .unionByName(added_open.select(*columns))
        )
        event_added = added_open.join(reactivated_ids, F.col("triple_id") == F.col("closed_id"), "left").select(
            F.lit(snapshot).alias("snapshot_id"),
            F.lit("triple").alias("object_type"),
            F.col("triple_id").alias("object_id"),
            F.when(F.col("closed_id").isNotNull(), F.lit("reactivated")).otherwise(F.lit("added")).alias("change_type"),
            F.col("predicate").alias("detail"),
            F.lit(self.recorded_at).alias("recorded_at"),
        )
        event_changed = joined.filter(changed).select(
            F.lit(snapshot).alias("snapshot_id"),
            F.lit("triple").alias("object_type"),
            F.col("n.triple_id").alias("object_id"),
            F.lit("evidence_or_conflict_updated").alias("change_type"),
            F.col("n.predicate").alias("detail"),
            F.lit(self.recorded_at).alias("recorded_at"),
        )
        event_closed = closed_now.select(
            F.lit(snapshot).alias("snapshot_id"),
            F.lit("triple").alias("object_type"),
            F.col("triple_id").alias("object_id"),
            F.lit("deactivated").alias("change_type"),
            F.col("predicate").alias("detail"),
            F.lit(self.recorded_at).alias("recorded_at"),
        )
        events = event_added.unionByName(event_changed).unionByName(event_closed)
        count = self.persist_events(events, "triples")
        return self.store.replace_table("history_triples", combined), count

    def update_entities(self, current: DataFrame) -> Tuple[DataFrame, int]:
        LOGGER.info("EvolutionTracker: Initiating schema entity update tracking...")
        snapshot = self.snapshot_id
        new = current.select(
            "entity_id",
            "canonical_name",
            F.col("entity_type").alias("entity_type"),
            "fine_type",
            "frequency",
            "document_count",
            "aliases",
        )
        previous = self.store.read("history_entities")
        if previous is None:
            LOGGER.info("EvolutionTracker: Instantiating brand new entity history layout...")
            created = (
                new.withColumn("status", F.lit("active"))
                .withColumn("first_seen_snapshot", F.lit(snapshot))
                .withColumn("last_seen_snapshot", F.lit(snapshot))
                .withColumn("deactivated_in_snapshot", F.lit(None).cast("string"))
            )
            events = created.select(
                F.lit(snapshot).alias("snapshot_id"),
                F.lit("entity").alias("object_type"),
                F.col("entity_id").alias("object_id"),
                F.lit("added").alias("change_type"),
                F.col("canonical_name").alias("detail"),
                F.lit(self.recorded_at).alias("recorded_at"),
            )
            count = self.persist_events(events, "entities")
            return self.store.replace_table("history_entities", created), count

        h = previous.alias("h")
        n = new.alias("n")
        joined = h.join(n, F.col("h.entity_id") == F.col("n.entity_id"), "full_outer")
        present = F.col("n.entity_id").isNotNull()
        known = F.col("h.entity_id").isNotNull()
        merged = joined.select(
            F.coalesce(F.col("n.entity_id"), F.col("h.entity_id")).alias("entity_id"),
            F.when(present, F.col("n.canonical_name")).otherwise(F.col("h.canonical_name")).alias("canonical_name"),
            F.when(present, F.col("n.entity_type")).otherwise(F.col("h.entity_type")).alias("entity_type"),
            F.when(present, F.col("n.fine_type")).otherwise(F.col("h.fine_type")).alias("fine_type"),
            F.when(present, F.col("n.frequency")).otherwise(F.col("h.frequency")).alias("frequency"),
            F.when(present, F.col("n.document_count")).otherwise(F.col("h.document_count")).alias("document_count"),
            F.when(present, F.col("n.aliases")).otherwise(F.col("h.aliases")).alias("aliases"),
            F.when(present, F.lit("active")).otherwise(F.lit("inactive")).alias("status"),
            F.when(known, F.col("h.first_seen_snapshot")).otherwise(F.lit(snapshot)).alias("first_seen_snapshot"),
            F.when(present, F.lit(snapshot)).otherwise(F.col("h.last_seen_snapshot")).alias("last_seen_snapshot"),
            F.when(present, F.lit(None).cast("string"))
            .when(F.col("h.status") == "active", F.lit(snapshot))
            .otherwise(F.col("h.deactivated_in_snapshot"))
            .alias("deactivated_in_snapshot"),
        )
        events = joined.select(
            F.lit(snapshot).alias("snapshot_id"),
            F.lit("entity").alias("object_type"),
            F.coalesce(F.col("n.entity_id"), F.col("h.entity_id")).alias("object_id"),
            F.when(present & ~known, F.lit("added"))
            .when(
                present & known & (F.col("h.status") == "inactive"),
                F.lit("reactivated"),
            )
            .when(~present & known & (F.col("h.status") == "active"), F.lit("deactivated"))
            .alias("change_type"),
            F.coalesce(F.col("n.canonical_name"), F.col("h.canonical_name")).alias("detail"),
            F.lit(self.recorded_at).alias("recorded_at"),
        ).filter(F.col("change_type").isNotNull())
        count = self.persist_events(events, "entities")
        return self.store.replace_table("history_entities", merged), count

    def update_conflicts(self, conflicts: DataFrame) -> int:
        LOGGER.info("EvolutionTracker: Syncing history logs for unresolved domain and range conflicts...")
        snapshot = self.snapshot_id
        current = conflicts.select("conflict_id", "conflict_type", "predicate").distinct()
        previous = self.store.read("history_conflicts_last_snapshot")
        if previous is None:
            events = current.select(
                F.lit(snapshot).alias("snapshot_id"),
                F.lit("conflict").alias("object_type"),
                F.col("conflict_id").alias("object_id"),
                F.lit("conflict_detected").alias("change_type"),
                F.col("conflict_type").alias("detail"),
                F.lit(self.recorded_at).alias("recorded_at"),
            )
        else:
            appeared = current.join(previous.select("conflict_id"), "conflict_id", "left_anti").select(
                F.lit(snapshot).alias("snapshot_id"),
                F.lit("conflict").alias("object_type"),
                F.col("conflict_id").alias("object_id"),
                F.lit("conflict_detected").alias("change_type"),
                F.col("conflict_type").alias("detail"),
                F.lit(self.recorded_at).alias("recorded_at"),
            )
            vanished = previous.join(current.select("conflict_id"), "conflict_id", "left_anti").select(
                F.lit(snapshot).alias("snapshot_id"),
                F.lit("conflict").alias("object_type"),
                F.col("conflict_id").alias("object_id"),
                F.lit("conflict_no_longer_present").alias("change_type"),
                F.col("conflict_type").alias("detail"),
                F.lit(self.recorded_at).alias("recorded_at"),
            )
            events = appeared.unionByName(vanished)
        count = self.persist_events(events, "conflicts")
        self.store.replace_table("history_conflicts_last_snapshot", current)
        LOGGER.info("EvolutionTracker: Conflicts tracking updated successfully")
        return count
