"""Phase 1: knowledge acquisition (sampling, cleaning, NLP, typing, coref, relations)."""

from __future__ import annotations

import math
import os
from dataclasses import asdict
from typing import Dict, Optional, Tuple

import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from eskg.jobs.context import PipelineContext
from eskg.model.schemas import RELATION_PREDICTION_SCHEMA
from eskg.model.status import StageStatus
from eskg.tasks.acquisition.cleaner import TextCleaner
from eskg.tasks.acquisition.nlp_batch import flatten_nlp
from eskg.tasks.coref.resolver import CorefResolver
from eskg.tasks.entity.typer import EntityTyper
from eskg.tasks.evolution.fingerprint import pipeline_fingerprint
from eskg.tasks.refinement.confidence import resolve_ner_thresholds
from eskg.tasks.refinement.entity_table import build_entity_table
from eskg.tasks.relation.backend import resolve_relation_backend
from eskg.tasks.relation.extractor import RelationExtractor
from eskg.utils.io import path_exists_with_data, sha1_text, utc_now_iso, write_json
from eskg.utils.log import LOGGER
from eskg.utils.progress import create_phase_bar
from eskg.utils.spark import ids_frame


class AcquisitionJob:
    def __init__(self, ctx: PipelineContext):
        self.ctx = ctx

    def _relation_predictions(
        self,
        sentences: DataFrame,
        typed_mentions: DataFrame,
        tokens: Optional[DataFrame] = None,
    ) -> Tuple[Optional[DataFrame], Dict[str, object]]:
        extractor = RelationExtractor(self.ctx.config)
        backend, backend_reason = resolve_relation_backend(self.ctx.config)

        LOGGER.info(
            'RelationExtractor: Selected backend="%s" (%s)...',
            backend,
            backend_reason,
        )

        if backend not in {"rebel", "dep", "pattern"}:
            raise ValueError(f"Unsupported relation backend: {backend}")

        method = {
            "pattern": "pattern_rules",
            "dep": "dependency_sdp",
            "rebel": "sentence_level_seq2seq",
        }[backend]

        ok, dependency_reason = extractor.dependencies_available(backend)
        if not ok:
            if backend == "dep":
                LOGGER.warning("Dep unavailable (%s); falling back to pattern", dependency_reason)
                backend = "pattern"
                method = "pattern_rules"
                ok, dependency_reason = extractor.dependencies_available("pattern")

            if not ok:
                return None, {
                    "status": StageStatus.UNAVAILABLE,
                    "backend": backend,
                    "backend_reason": backend_reason,
                    "reason": dependency_reason,
                }

        total_sentences = int(sentences.count())
        LOGGER.info(
            "RelationExtractor: Filtering candidate sentences from %d total sentences...",
            total_sentences,
        )

        candidates = self.ctx.materialize(
            extractor.candidate_sentences(sentences, typed_mentions),
            "relation_candidates",
        )

        candidate_count = int(candidates.count())
        reduction_pct = 100.0 * (total_sentences - candidate_count) / total_sentences if total_sentences > 0 else 0.0

        LOGGER.info(
            "RelationExtractor: Retained %d/%d candidate sentences (filtered out %.1f%% non-candidate sentences)",
            candidate_count,
            total_sentences,
            reduction_pct,
        )

        if candidate_count == 0:
            LOGGER.info("RelationExtractor: No candidate sentences found. Skipping relation prediction.")
            return None, {
                "status": StageStatus.SKIPPED,
                "backend": backend,
                "backend_reason": backend_reason,
                "method": method,
                "model": self.ctx.config.relation_model if backend == "rebel" else None,
                "total_sentences": total_sentences,
                "candidate_sentences": 0,
                "filtered_out_percent": round(reduction_pct, 2),
                "predicted_triples": 0,
                "reason": "No sentences contain at least two valid entities",
            }

        LOGGER.info(
            'RelationExtractor: Starting prediction with backend="%s"...',
            backend,
        )

        if backend == "pattern":
            predictions = self.ctx.materialize(
                extractor.predict_pattern(candidates, typed_mentions),
                "relation_predictions",
            )
        elif backend == "dep":
            if tokens is None:
                LOGGER.warning("Tokens unavailable for Dependency backend; falling back to pattern")
                backend = "pattern"
                method = "pattern_rules"
                predictions = self.ctx.materialize(
                    extractor.predict_pattern(candidates, typed_mentions),
                    "relation_predictions",
                )
            else:
                predictions = self.ctx.materialize(
                    extractor.predict_dependency(candidates, typed_mentions, tokens),
                    "relation_predictions",
                )
        elif backend == "rebel":
            cfg = self.ctx.config
            slice_size = max(1, int(cfg.relation_checkpoint_sentences))
            slices = max(1, math.ceil(candidate_count / slice_size))
            signature = sha1_text(
                f"{candidate_count}:{slices}:{cfg.relation_model}:{cfg.relation_num_beams}:"
                f"{cfg.relation_max_input_tokens}:{cfg.relation_max_new_tokens}"
            )[:12]
            checkpoint_root = os.path.join(self.ctx.run_dir, "relation_ckpt", signature)
            for index in range(slices):
                target = os.path.join(checkpoint_root, f"slice={index}")
                if path_exists_with_data(target):
                    continue
                part = candidates.filter(F.pmod(F.hash("document_id", "sentence_id"), F.lit(slices)) == index)
                extractor.predict(part, total_candidates=None).write.mode("overwrite").parquet(target)
            predictions = self.ctx.materialize(
                self.ctx.spark.read.schema(RELATION_PREDICTION_SCHEMA).parquet(
                    os.path.join(checkpoint_root, "slice=*")
                ),
                "relation_predictions",
            )

        predicted_count = int(predictions.count())
        LOGGER.info(
            "RelationExtractor: Finished predicting %d raw triples",
            predicted_count,
        )

        return predictions, {
            "status": StageStatus.IMPLEMENTED,
            "backend": backend,
            "backend_reason": backend_reason,
            "method": method,
            "model": self.ctx.config.relation_model if backend == "rebel" else None,
            "total_sentences": total_sentences,
            "candidate_sentences": candidate_count,
            "filtered_out_percent": round(reduction_pct, 2),
            "predicted_triples": predicted_count,
            "probability_semantics": ("per_triple_geometric_mean_of_generated_token_probabilities_not_calibrated"),
        }

    def _export_raw_kg(self) -> None:
        store = self.ctx.store
        mentions = store.read("raw_mentions")
        sentences = store.read("raw_sentences")
        if mentions is None or sentences is None:
            self.ctx.report.stage("raw_kg", StageStatus.UNAVAILABLE, reason="no mentions in store")
            return
        raw_entities = build_entity_table(mentions, sentences).drop("context")
        raw_entities.write.mode("overwrite").parquet(os.path.join(self.ctx.raw_kg_dir, "entities"))
        raw_triples = store.read("raw_triples")
        triple_count = None
        if raw_triples is not None:
            raw_triples.write.mode("overwrite").parquet(os.path.join(self.ctx.raw_kg_dir, "triples"))
            triple_count = int(raw_triples.count())
        self.ctx.report.stage(
            "raw_kg",
            StageStatus.IMPLEMENTED,
            entities=int(raw_entities.count()),
            triples=triple_count,
            mentions_location=store.path("raw_mentions"),
            triples_note="relations come only from the relation extraction model; co-occurrence is not used as a relation",
        )

    def run(self) -> None:
        LOGGER.info("=== Starting Phase 1 : Acquisition ===")
        cfg = self.ctx.config
        spark = self.ctx.spark
        pbar = create_phase_bar(7, "Phase 1: Acquisition")

        try:
            # Stage 1: Sampling
            pbar.set_postfix_str("1/7 Sampling dataset")
            manifest = self.ctx.ensure_sample()
            self.ctx.report.stage(
                "sampling",
                StageStatus.IMPLEMENTED,
                sampled=manifest.get("sampled_documents_written"),
                total_rows=manifest.get("total_rows_in_dataset"),
                fraction_percent=manifest.get("sampling_fraction_percent"),
                seed=manifest.get("seed"),
                mode=manifest.get("sampling_mode"),
                input_quality=manifest.get("input_quality"),
                missing_ids_from_source=len(manifest.get("missing_ids_from_source", [])),
            )
            pbar.update(1)

            # Stage 2: Text Cleaning
            pbar.set_postfix_str("2/7 Cleaning texts")
            sample_dir = os.path.join(cfg.output_dir, "sample")
            raw_df = spark.read.parquet(sample_dir).select("document_id", "title", "source_link", "content")
            collected_at = utc_now_iso()
            kept, stats, full = TextCleaner(cfg).build_documents(raw_df, self.ctx.snapshot_id, collected_at)
            documents = self.ctx.materialize(kept, "documents_clean")
            full.unpersist()
            write_json(os.path.join(self.ctx.run_dir, "cleaning_report.json"), stats)
            self.ctx.report.stage(
                "cleaning",
                StageStatus.IMPLEMENTED,
                **{
                    k: v
                    for k, v in stats.items()
                    if k in {"kept", "excluded_too_short", "excluded_empty_after_cleaning"}
                },
            )
            pbar.update(1)

            # Stage 3: Change Detection
            pbar.set_postfix_str("3/7 Detecting changes")
            current_columns = ["document_id", "content_hash", "title", "source_link"]
            current_rows = documents.select(*current_columns).collect()
            current = pd.DataFrame.from_records(
                [row.asDict(recursive=True) for row in current_rows],
                columns=current_columns,
            )
            sample_ids = manifest.get("document_ids", [])
            plan, updated_registry = self.ctx.registry.plan(
                self.ctx.registry.load(),
                current,
                sample_ids,
                manifest.get("missing_ids_from_source", []),
                self.ctx.snapshot_id,
                pipeline_fingerprint(cfg),
                removal_on_missing=(cfg.evolution_scope == "manifest"),
            )
            self.ctx.plan = plan
            write_json(
                os.path.join(self.ctx.run_dir, "change_plan.json"),
                {"summary": plan.summary(), **asdict(plan)},
            )
            self.ctx.report.stage("change_detection", StageStatus.IMPLEMENTED, **plan.summary())
            pbar.update(1)

            to_process_ids = plan.ids_to_process()
            drop_ids = plan.ids_to_drop_from_store()
            store = self.ctx.store
            new_sentences = new_mentions = new_triples = new_tokens = None

            if to_process_ids:
                # Stage 4: Spark-NLP Execution
                pbar.set_postfix_str(f"4/7 Running Spark-NLP ({len(to_process_ids)} docs)")
                batch_paths, nlp_manager = self.ctx.run_nlp(
                    documents.join(ids_frame(spark, to_process_ids), "document_id", "inner")
                )
                spark = self.ctx.spark
                store = self.ctx.store
                documents = spark.read.parquet(os.path.join(self.ctx.run_dir, "documents_clean"))
                to_process = documents.join(ids_frame(spark, to_process_ids), "document_id", "inner")
                nlp_df = spark.read.parquet(*batch_paths)
                self.ctx.report.stage(
                    "nlp_execution",
                    StageStatus.IMPLEMENTED,
                    mode="isolated_worker_process_per_batch",
                    batches=len(batch_paths),
                    executed=nlp_manager.executed,
                    resumed=nlp_manager.skipped,
                    node_worker=nlp_manager.worker_script,
                )
                pbar.update(1)

                # Stage 5: Entity Typing & Coreference
                pbar.set_postfix_str("5/7 Typing entities & coref")
                sentences, mentions, tokens = flatten_nlp(nlp_df, cfg.save_tokens)
                typed = EntityTyper(cfg).apply(mentions)
                coref = CorefResolver(cfg)
                if coref.backend == "none":
                    self.ctx.report.stage(
                        "coreference",
                        StageStatus.SKIPPED,
                        reason="coref_backend is none",
                    )
                elif coref.available():
                    LOGGER.info(
                        "Coreference: backend=%s device=%s (%s)",
                        coref.backend,
                        coref.device,
                        coref.reason,
                    )
                    clusters = self.ctx.materialize(coref.run(to_process, typed), "coref_clusters")
                    typed = CorefResolver.attach(typed, clusters)
                    self.ctx.report.stage(
                        "coreference",
                        StageStatus.IMPLEMENTED,
                        backend=coref.backend,
                        device=coref.device,
                        reason=coref.reason,
                    )
                else:
                    self.ctx.report.stage(
                        "coreference",
                        StageStatus.UNAVAILABLE,
                        reason="fastcoref not installed",
                    )
                new_sentences = self.ctx.materialize(sentences, "sentences")
                new_mentions = self.ctx.materialize(typed, "mentions_typed")
                self.ctx.report.set("ner_confidence", resolve_ner_thresholds(cfg, new_mentions))
                if tokens is not None:
                    new_tokens = self.ctx.materialize(tokens, "tokens")

                mention_summary = new_mentions.agg(
                    F.count("*").alias("mentions"),
                    F.sum(F.when(F.col("confidence").isNotNull(), 1).otherwise(0)).alias("mentions_with_confidence"),
                ).first()
                distribution_rows = (
                    new_mentions.select(
                        F.explode(
                            F.array(
                                F.struct(
                                    F.lit("label").alias("_kind"),
                                    F.col("label").cast("string").alias("_value"),
                                ),
                                F.struct(
                                    F.lit("typing_method").alias("_kind"),
                                    F.col("typing_method").cast("string").alias("_value"),
                                ),
                            )
                        ).alias("_item")
                    )
                    .select(
                        F.col("_item._kind").alias("_kind"),
                        F.col("_item._value").alias("_value"),
                    )
                    .groupBy("_kind", "_value")
                    .agg(F.count("*").alias("n"))
                    .collect()
                )
                label_distribution = {
                    row["_value"]: int(row["n"])
                    for row in distribution_rows
                    if row["_kind"] == "label" and row["_value"] is not None
                }
                typing_methods = {
                    row["_value"]: int(row["n"])
                    for row in distribution_rows
                    if row["_kind"] == "typing_method" and row["_value"] is not None
                }
                self.ctx.report.stage(
                    "ner_and_typing",
                    StageStatus.IMPLEMENTED,
                    ner_model=cfg.ner_model,
                    embeddings_model=cfg.embeddings_model,
                    sentences=int(new_sentences.agg(F.count("*").alias("n")).first()["n"] or 0),
                    mentions=int(mention_summary["mentions"] or 0),
                    mentions_with_confidence=int(mention_summary["mentions_with_confidence"] or 0),
                    label_distribution=label_distribution,
                    typing_methods=typing_methods,
                    context_based_typing="not_implemented",
                )
                pbar.update(1)

                # Stage 6: Relation Extraction
                pbar.set_postfix_str("6/7 Extracting relations")
                predictions, relation_info = self._relation_predictions(new_sentences, new_mentions, new_tokens)
                if predictions is not None:
                    raw_new = RelationExtractor.link_to_mentions(
                        predictions,
                        new_mentions,
                        new_sentences,
                        method=relation_info["method"],
                    )
                    new_triples = self.ctx.materialize(raw_new, "raw_triples_new")
                    relation_info["linked_triples"] = int(new_triples.count())
                self.ctx.report.stage("relation_extraction", relation_info.pop("status"), **relation_info)
                pbar.update(1)
            else:
                LOGGER.info("No new or changed documents; NLP stages skipped")
                self.ctx.report.stage(
                    "ner_and_typing",
                    StageStatus.SKIPPED,
                    reason="no documents to process",
                )
                pbar.update(3)

            # Stage 7: Merge Store & Export Raw KG
            pbar.set_postfix_str("7/7 Merging raw store & exporting KG")
            doc_meta = None
            if to_process_ids:
                doc_meta = documents.join(ids_frame(spark, to_process_ids), "document_id", "inner").drop(
                    "clean_content"
                )
            store.merge_table("documents", doc_meta, drop_ids)
            store.merge_table("raw_sentences", new_sentences, drop_ids)
            store.merge_table("raw_mentions", new_mentions, drop_ids)
            store.merge_table("raw_triples", new_triples, drop_ids)
            if cfg.save_tokens:
                store.merge_table("raw_tokens", new_tokens, drop_ids)
            self.ctx.registry.save(updated_registry)
            self._export_raw_kg()
            pbar.update(1)
            pbar.set_postfix_str("Done")
        finally:
            pbar.close()

        LOGGER.info("=== Phase 1 : Acquisition Complete ===")
