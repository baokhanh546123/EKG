"""Phase 2: knowledge refinement job."""

from __future__ import annotations

import os

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from eskg.jobs.context import PipelineContext
from eskg.model.status import StageStatus
from eskg.tasks.evolution.tracker import EvolutionTracker
from eskg.tasks.export.graph_exporter import GraphExporter
from eskg.tasks.refinement.confidence import resolve_ner_thresholds
from eskg.tasks.refinement.pipeline import RefinementPipeline
from eskg.utils.io import write_json
from eskg.utils.log import LOGGER


class RefinementJob:
    def __init__(self, ctx: PipelineContext):
        self.ctx = ctx

    def _cooccurrence_candidates(self, resolved_mentions: DataFrame) -> int:
        a = (
            resolved_mentions.select("document_id", "sentence_id", F.col("canonical_id").alias("a_id"))
            .distinct()
            .alias("a")
        )
        b = (
            resolved_mentions.select("document_id", "sentence_id", F.col("canonical_id").alias("b_id"))
            .distinct()
            .alias("b")
        )
        pairs = (
            a.join(b, ["document_id", "sentence_id"])
            .filter(F.col("a_id") < F.col("b_id"))
            .groupBy("a_id", "b_id")
            .agg(
                F.count("*").alias("sentence_count"),
                F.countDistinct("document_id").alias("document_count"),
            )
        )
        path = os.path.join(self.ctx.refined_dir, "cooccurrence_candidates")
        pairs.write.mode("overwrite").parquet(path)
        return int(self.ctx.spark.read.parquet(path).count())

    def run(self) -> None:
        LOGGER.info("=== Starting Phase 2 : Refinement ===")
        cfg = self.ctx.config
        store = self.ctx.store
        mentions = store.read("raw_mentions")
        sentences = store.read("raw_sentences")
        documents = store.read("documents")
        if mentions is None or sentences is None or documents is None:
            self.ctx.report.stage(
                "refinement",
                StageStatus.UNAVAILABLE,
                reason="raw store is empty; run phase 1 first",
            )
            return
        raw_triples = store.read("raw_triples")
        tracker = EvolutionTracker(self.ctx.spark, store, self.ctx.snapshot_id)
        preferred = tracker.previous_canonical_entities()
        pipeline = RefinementPipeline(self.ctx.spark, cfg, self.ctx.refined_dir)
        self.ctx.report.set("ner_confidence", resolve_ner_thresholds(cfg, mentions))
        outcome = pipeline.run(mentions, sentences, raw_triples, documents, preferred)
        stats = outcome["stats"]
        if outcome["refined_triples"] is not None:
            stats["graph"] = GraphExporter(self.ctx.spark, self.ctx.refined_dir).export(
                outcome["entities"], outcome["refined_triples"]
            )
        if cfg.export_cooccurrence_candidates:
            resolved = self.ctx.spark.read.parquet(os.path.join(self.ctx.refined_dir, "mentions_resolved"))
            stats["cooccurrence_candidate_pairs"] = self._cooccurrence_candidates(resolved)
            stats["cooccurrence_note"] = "auxiliary_candidates_only_not_relations"
        write_json(os.path.join(self.ctx.refined_dir, "refinement_report.json"), stats)
        self.ctx.report.stage("refinement", StageStatus.IMPLEMENTED, **stats)
        LOGGER.info("=== Phase 2 : Refinement Complete ===")
