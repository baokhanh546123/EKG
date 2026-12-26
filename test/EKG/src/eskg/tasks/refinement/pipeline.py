"""Phase 2 refinement pipeline."""

from __future__ import annotations

import os
import time
from typing import Dict, List, Optional, Tuple

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from eskg.model.config import Config
from eskg.model.schemas import MAPPING_SCHEMA
from eskg.model.status import StageStatus
from eskg.tasks.refinement.confidence import ConfidenceFilter
from eskg.tasks.refinement.conflicts import ConflictDetector
from eskg.tasks.refinement.entity_resolver import EntityResolver
from eskg.tasks.refinement.entity_table import build_entity_table, mode_by
from eskg.tasks.refinement.validator import SchemaValidator
from eskg.utils.log import LOGGER
from eskg.utils.progress import create_phase_bar


class RefinementPipeline:
    def __init__(self, spark: SparkSession, config: Config, out_dir: str):
        self.spark = spark
        self.config = config
        self.out_dir = out_dir

    def _write(self, df: DataFrame, name: str) -> DataFrame:
        path = os.path.join(self.out_dir, name)
        df.write.mode("overwrite").parquet(path)
        return self.spark.read.parquet(path)

    def run(
        self,
        mentions: DataFrame,
        sentences: DataFrame,
        raw_triples: Optional[DataFrame],
        documents: DataFrame,
        preferred_canonicals: Optional[set] = None,
    ) -> Dict[str, object]:
        LOGGER.info("RefinementPipeline: Starting refinement workflow...")
        t_start = time.perf_counter()
        cfg = self.config
        stats: Dict[str, object] = {}
        conf = ConfidenceFilter(cfg)

        pbar = create_phase_bar(7, "Phase 2: Refinement")
        try:
            # Stage 1: Confidence Filtering
            pbar.set_postfix_str("1/7 Filtering NER confidence")
            kept_mentions, rejected_mentions = conf.filter_mentions(mentions)
            conf_check = mentions.agg(
                F.count("*").alias("n"),
                F.sum(F.when(F.col("confidence").isNull() | F.isnan("confidence"), 1).otherwise(0)).alias("missing"),
            ).first()
            total_m = int(conf_check["n"] or 0)
            missing_m = int(conf_check["missing"] or 0)

            kept_mentions = self._write(kept_mentions, "mentions_kept")
            rejected_mentions = self._write(rejected_mentions, "mentions_rejected")

            mention_metrics = (
                kept_mentions.select(
                    F.lit("kept").alias("_bucket"),
                    F.when(F.col("confidence_status") == "confidence_missing", 1).otherwise(0).alias("_missing"),
                )
                .unionByName(
                    rejected_mentions.select(
                        F.lit("rejected").alias("_bucket"),
                        F.lit(0).alias("_missing"),
                    )
                )
                .groupBy("_bucket")
                .agg(
                    F.count("*").alias("_rows"),
                    F.sum("_missing").alias("_missing"),
                )
                .collect()
            )
            mention_metrics = {
                row["_bucket"]: {"_rows": row["_rows"], "_missing": row["_missing"]} for row in mention_metrics
            }
            kept_count = int(mention_metrics.get("kept", {}).get("_rows", 0) or 0)
            rejected_count = int(mention_metrics.get("rejected", {}).get("_rows", 0) or 0)
            stats["mentions_kept"] = kept_count
            stats["mentions_rejected"] = rejected_count
            stats["mentions_total"] = kept_count + rejected_count
            stats["mentions_confidence_missing"] = missing_m
            if total_m and missing_m / total_m > 0.05:
                raise RuntimeError(
                    f"NER confidence missing for {missing_m}/{total_m} mentions; "
                    "check NerDLModel.setIncludeConfidence(True) in nlp_worker.py and rerun NLP batches"
                )
            pbar.update(1)

            # Stage 2: Build Raw Entity Table
            pbar.set_postfix_str("2/7 Building raw entity table")
            entity_table = build_entity_table(kept_mentions, sentences)
            entities_pd = entity_table.toPandas()
            stats["entities_before_resolution"] = int(len(entities_pd))
            pbar.update(1)

            # Stage 3: Extract Coref Pairs
            pbar.set_postfix_str("3/7 Extracting coref pairs")
            coref_pairs = self._coref_pairs(kept_mentions)
            pbar.update(1)

            # Stage 4: Entity Resolution
            pbar.set_postfix_str("4/7 Resolving & clustering entities")
            resolver = EntityResolver(self.spark, cfg)
            mapping_pd = resolver.resolve(entities_pd, kept_mentions, coref_pairs, preferred_canonicals)
            stats["entity_resolution"] = resolver.stats
            mapping = self.spark.createDataFrame(
                mapping_pd.astype({"resolution_score": "float64"}),
                schema=MAPPING_SCHEMA,
            )
            mapping = self._write(mapping, "entity_mapping")
            pbar.update(1)

            # Stage 5: Project Canonical IDs to Mentions
            pbar.set_postfix_str("5/7 Projecting canonical IDs")
            resolved_mentions = kept_mentions.join(mapping.select("entity_id", "canonical_id"), "entity_id", "left")
            resolved_mentions = self._write(resolved_mentions, "mentions_resolved")
            pbar.update(1)

            # Stage 6: Generate Canonical Entities Table
            pbar.set_postfix_str("6/7 Generating canonical entities")
            canonical_entities = self._build_canonical_entities(resolved_mentions, entity_table, mapping)
            canonical_entities = self._write(canonical_entities, "entities_refined")
            stats["entities_refined"] = int(canonical_entities.count())
            pbar.update(1)

            # Stage 7: Refine & Validate Triples
            pbar.set_postfix_str("7/7 Refining & validating triples")
            triples_stats, refined_triples = self._refine_triples(
                raw_triples, kept_mentions, mapping, canonical_entities, documents, conf
            )
            stats.update(triples_stats)
            pbar.update(1)
            pbar.set_postfix_str("Done")
        finally:
            pbar.close()

        LOGGER.info(
            "RefinementPipeline: Workflow complete. Elapsed time: %.4f seconds",
            time.perf_counter() - t_start,
        )
        return {
            "stats": stats,
            "refined_triples": refined_triples,
            "entities": canonical_entities,
        }

    def _coref_pairs(self, mentions: DataFrame) -> List[Tuple[str, str]]:
        if "coref_cluster" not in mentions.columns:
            LOGGER.info(
                "RefinementPipeline: Coreference attribute missing in dataframe schema; skipping coref pair generation."
            )
            return []
        grouped = (
            mentions.filter(F.col("coref_cluster").isNotNull())
            .groupBy("coref_cluster", "coarse_type")
            .agg(F.array_sort(F.collect_set("entity_id")).alias("ids"))
            .filter(F.size("ids") >= 2)
            .select(
                F.col("ids")[0].alias("anchor"),
                F.explode(F.slice("ids", 2, 100000)).alias("other"),
            )
            .distinct()
        )
        pairs = [(r["anchor"], r["other"]) for r in grouped.collect()]
        LOGGER.info(
            "RefinementPipeline: Found %d unique coreference cluster entity pairs",
            len(pairs),
        )
        return pairs

    def _build_canonical_entities(self, resolved: DataFrame, entity_table: DataFrame, mapping: DataFrame) -> DataFrame:
        canonical_names = entity_table.select(
            F.col("entity_id").alias("canonical_id"),
            F.col("canonical_surface").alias("canonical_name"),
            F.col("entity_key").alias("canonical_key"),
        )
        fine = mode_by(resolved, ["canonical_id"], "fine_type", "fine_type")
        aggregated = resolved.groupBy("canonical_id", "coarse_type").agg(
            F.count("*").alias("frequency"),
            F.countDistinct("document_id").alias("document_count"),
            F.array_sort(F.collect_set("surface")).alias("aliases"),
            F.array_sort(F.collect_set("entity_id")).alias("member_entity_ids"),
        )
        return (
            aggregated.join(fine, "canonical_id")
            .join(canonical_names, "canonical_id")
            .withColumnRenamed("canonical_id", "entity_id")
            .select(
                "entity_id",
                "canonical_name",
                "canonical_key",
                F.col("coarse_type").alias("entity_type"),
                "fine_type",
                "aliases",
                "frequency",
                "document_count",
                "member_entity_ids",
            )
        )

    def _refine_triples(
        self,
        raw_triples: Optional[DataFrame],
        kept_mentions: DataFrame,
        mapping: DataFrame,
        entities: DataFrame,
        documents: DataFrame,
        conf: ConfidenceFilter,
    ) -> Tuple[Dict[str, object], Optional[DataFrame]]:
        stats: Dict[str, object] = {}
        if raw_triples is None:
            LOGGER.warning("RefinementPipeline: Raw triples DataFrame is None; skipping triple refinement.")
            stats["triples_status"] = StageStatus.UNAVAILABLE
            return stats, None

        stats["raw_triples"] = int(raw_triples.count())
        LOGGER.info("RefinementPipeline: Total raw input triples: %d", stats["raw_triples"])

        LOGGER.info("RefinementPipeline: Filtering semantic triples using model threshold limits...")
        kept, rejected = conf.filter_triples(raw_triples, kept_mentions)
        rejected = self._write(rejected, "triples_rejected_confidence")
        stats["raw_triples_kept_after_confidence"] = int(kept.count())
        stats["raw_triples_rejected_by_confidence"] = int(rejected.count())
        LOGGER.info(
            "RefinementPipeline: Triple confidence filtering complete. Kept: %d, Rejected: %d",
            stats["raw_triples_kept_after_confidence"],
            stats["raw_triples_rejected_by_confidence"],
        )

        LOGGER.info("RefinementPipeline: Enriched triple entities mapping onto canonical nodes...")
        map_subject = mapping.select(
            F.col("entity_id").alias("subject_entity_id"),
            F.col("canonical_id").alias("subject_id"),
        )
        map_object = mapping.select(
            F.col("entity_id").alias("object_entity_id"),
            F.col("canonical_id").alias("object_id"),
        )
        names = entities.select("entity_id", "canonical_name", "entity_type", "fine_type")
        enriched = (
            kept.join(map_subject, "subject_entity_id", "left")
            .join(map_object, "object_entity_id", "left")
            .join(
                names.select(
                    F.col("entity_id").alias("subject_id"),
                    F.col("canonical_name").alias("subject_name"),
                    F.col("entity_type").alias("subject_canonical_type"),
                    F.col("fine_type").alias("subject_canonical_fine_type"),
                ),
                "subject_id",
                "left",
            )
            .join(
                names.select(
                    F.col("entity_id").alias("object_id"),
                    F.col("canonical_name").alias("object_name"),
                    F.col("entity_type").alias("object_canonical_type"),
                    F.col("fine_type").alias("object_canonical_fine_type"),
                ),
                "object_id",
                "left",
            )
            .join(
                documents.select("document_id", "title", "source_link", "snapshot_id", "content_hash"),
                "document_id",
                "left",
            )
        )

        evidence = F.struct(
            F.col("raw_triple_id"),
            F.col("document_id"),
            F.col("title").alias("document_title"),
            F.col("source_link"),
            F.col("snapshot_id").alias("document_snapshot_id"),
            F.col("content_hash").alias("document_content_hash"),
            F.col("sentence_id"),
            F.col("sentence_text"),
            F.col("subject_text").alias("subject_mention"),
            F.col("subject_begin"),
            F.col("subject_end"),
            F.col("object_text").alias("object_mention"),
            F.col("object_begin"),
            F.col("object_end"),
            F.col("sequence_probability"),
            F.col("subject_ner_confidence"),
            F.col("object_ner_confidence"),
            F.col("extraction_method"),
        )

        LOGGER.info("RefinementPipeline: Aggregating unique triples and generating evidentiary context records...")
        evidence_rank = Window.partitionBy("subject_id", "predicate", "object_id").orderBy(
            F.col("sequence_probability").desc_nulls_last(), F.col("raw_triple_id")
        )
        enriched = enriched.withColumn("_evidence_rank", F.row_number().over(evidence_rank))
        evidence_limit = int(self.config.max_evidence_per_triple)
        grouped = enriched.groupBy("subject_id", "predicate", "object_id").agg(
            F.first("subject_name").alias("subject_name"),
            F.first("subject_canonical_type").alias("subject_type"),
            F.first("subject_canonical_fine_type").alias("subject_fine_type"),
            F.first("object_name").alias("object_name"),
            F.first("object_canonical_type").alias("object_type"),
            F.first("object_canonical_fine_type").alias("object_fine_type"),
            F.count("*").alias("evidence_count"),
            F.countDistinct("document_id").alias("document_support"),
            F.countDistinct("document_id", "sentence_id").alias("sentence_support"),
            F.max("sequence_probability").alias("max_sequence_probability"),
            F.avg("sequence_probability").alias("mean_sequence_probability"),
            F.array_sort(F.collect_set("raw_triple_id")).alias("raw_triple_ids"),
            F.collect_list(F.when(F.col("_evidence_rank") <= evidence_limit, evidence)).alias("evidence"),
        )

        grouped = grouped.withColumn(
            "triple_id",
            F.sha1(F.concat_ws("|", "subject_id", "predicate", "object_id")),
        ).withColumn("evidence_hash", F.sha1(F.concat_ws(",", "raw_triple_ids")))

        LOGGER.info("RefinementPipeline: Verifying domain and range declarations against ontology schemas...")
        validator = SchemaValidator(self.spark, self.config)
        valid, quarantined = validator.validate(grouped)
        quarantined = self._write(quarantined, "triples_quarantine")
        valid = self._write(valid, "triples_validated")

        LOGGER.info(
            "RefinementPipeline: Executing integrity check to identify functional and asymmetric contradictions..."
        )
        conflicts = ConflictDetector(self.config).detect(valid)
        conflicts = self._write(conflicts, "conflicts")
        conflicted_ids = (
            conflicts.select(F.explode("triple_ids").alias("triple_id"))
            .distinct()
            .withColumn("conflict_flag", F.lit(True))
        )

        refined = (
            valid.join(conflicted_ids, "triple_id", "left")
            .withColumn("conflict_flag", F.coalesce("conflict_flag", F.lit(False)))
            .drop("raw_triple_ids")
        )
        refined = self._write(refined, "triples_refined")

        grouped_metrics = grouped.agg(
            F.count("*").alias("unique_triples"),
            F.sum(F.when(F.col("evidence_count") > 1, 1).otherwise(0)).alias("multiple_evidence"),
            F.sum(F.when(F.col("document_support") > 1, 1).otherwise(0)).alias("multiple_documents"),
        ).first()
        stats["triples_unique_after_dedup"] = int(grouped_metrics["unique_triples"] or 0)
        stats["triple_rows_merged_as_duplicates"] = int(stats["raw_triples_kept_after_confidence"]) - int(
            stats["triples_unique_after_dedup"]
        )
        stats["triples_with_multiple_evidence"] = int(grouped_metrics["multiple_evidence"] or 0)
        stats["triples_with_multiple_documents"] = int(grouped_metrics["multiple_documents"] or 0)
        LOGGER.info(
            "RefinementPipeline: Deduplication analysis. Unique Triples: %d, Merged Duplicates: %d, Multi-document Support: %d",
            stats["triples_unique_after_dedup"],
            stats["triple_rows_merged_as_duplicates"],
            stats["triples_with_multiple_documents"],
        )

        metric_rows = (
            refined.select(
                F.lit("triples_refined").alias("_metric"),
                F.lit("__total__").alias("_reason"),
                F.col("triple_id").cast("string").alias("_row_id"),
            )
            .unionByName(
                conflicts.select(
                    F.lit("conflicts_detected").alias("_metric"),
                    F.lit("__total__").alias("_reason"),
                    F.col("conflict_id").cast("string").alias("_row_id"),
                )
            )
            .unionByName(
                quarantined.select(
                    F.lit("triples_quarantined").alias("_metric"),
                    F.lit("__total__").alias("_reason"),
                    F.col("triple_id").cast("string").alias("_row_id"),
                )
            )
            .unionByName(
                quarantined.select(
                    F.lit("triples_quarantined").alias("_metric"),
                    F.explode_outer("validation_errors").alias("_reason"),
                    F.col("triple_id").cast("string").alias("_row_id"),
                ).filter(F.col("_reason").isNotNull())
            )
        )
        metric_results = (
            metric_rows.groupBy("_metric", "_reason")
            .agg(
                F.count("*").alias("_rows"),
                F.countDistinct("_row_id").alias("_distinct_rows"),
            )
            .collect()
        )
        metric_totals = {
            row["_metric"]: int(row["_rows"] or 0) for row in metric_results if row["_reason"] == "__total__"
        }
        stats["triples_refined"] = metric_totals.get("triples_refined", 0)
        stats["triples_quarantined"] = metric_totals.get("triples_quarantined", 0)
        stats["conflicts_detected"] = metric_totals.get("conflicts_detected", 0)
        stats["quarantine_reasons"] = {
            row["_reason"]: int(row["_distinct_rows"] or 0)
            for row in metric_results
            if row["_metric"] == "triples_quarantined" and row["_reason"] != "__total__"
        }
        stats["conflict_resolution"] = "not_implemented_conflicts_are_flagged_and_preserved"
        LOGGER.info(
            "RefinementPipeline: Final Triple metrics. Refined: %d, Quarantined: %d, Conflicts: %d",
            stats["triples_refined"],
            stats["triples_quarantined"],
            stats["conflicts_detected"],
        )
        return stats, refined
