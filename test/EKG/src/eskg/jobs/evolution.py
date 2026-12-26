"""Phase 3: knowledge evolution job."""

from __future__ import annotations

import os
from typing import Dict

from pyspark.sql import functions as F

from eskg.jobs.context import PipelineContext
from eskg.model.change_plan import ChangePlan
from eskg.model.status import StageStatus
from eskg.tasks.evolution.tracker import EvolutionTracker
from eskg.utils.io import read_json
from eskg.utils.log import LOGGER
from eskg.utils.progress import create_phase_bar


class EvolutionJob:
    def __init__(self, ctx: PipelineContext):
        self.ctx = ctx

    def run(self) -> None:
        LOGGER.info("=== Starting Phase 3 : Evolution ===")
        store = self.ctx.store
        entities_path = os.path.join(self.ctx.refined_dir, "entities_refined")
        if not os.path.isdir(entities_path):
            self.ctx.report.stage(
                "evolution",
                StageStatus.UNAVAILABLE,
                reason="refined entities not found; run phase 2 first",
            )
            return

        pbar = create_phase_bar(5, "Phase 3: Evolution")
        try:
            tracker = EvolutionTracker(self.ctx.spark, store, self.ctx.snapshot_id)
            summary: Dict[str, object] = {}

            # Stage 1: Load Change Plan & Persist Document Events
            pbar.set_postfix_str("1/5 Logging document events")
            plan = self.ctx.plan
            if plan is None:
                plan_path = os.path.join(self.ctx.run_dir, "change_plan.json")
                if os.path.exists(plan_path):
                    payload = read_json(plan_path)
                    plan = ChangePlan(**{k: v for k, v in payload.items() if k != "summary"})
            if plan is not None:
                summary["document_events"] = tracker.persist_events(tracker.document_events(plan), "documents")
            pbar.update(1)

            # Stage 2: Update Entity History
            pbar.set_postfix_str("2/5 Updating entity history")
            entities = self.ctx.spark.read.parquet(entities_path)
            _, entity_events = tracker.update_entities(entities)
            summary["entity_events"] = entity_events
            pbar.update(1)

            triples_path = os.path.join(self.ctx.refined_dir, "triples_refined")
            if os.path.isdir(triples_path):
                # Stage 3: Update Triple History
                pbar.set_postfix_str("3/5 Updating triple history")
                _, triple_events = tracker.update_triples(self.ctx.spark.read.parquet(triples_path))
                summary["triple_events"] = triple_events
                pbar.update(1)

                # Stage 4: Update Conflict History
                pbar.set_postfix_str("4/5 Updating conflict history")
                conflicts_path = os.path.join(self.ctx.refined_dir, "conflicts")
                if os.path.isdir(conflicts_path):
                    summary["conflict_events"] = tracker.update_conflicts(self.ctx.spark.read.parquet(conflicts_path))
                pbar.update(1)

                # Stage 5: Compute Snapshot Metrics
                pbar.set_postfix_str("5/5 Computing snapshot metrics")
                history = store.read("history_triples")
                history_metrics = history.agg(
                    F.count("*").alias("history_rows"),
                    F.sum(F.when(F.col("valid_to").isNull(), 1).otherwise(0)).alias("active_triples"),
                ).first()
                summary["history_rows"] = int(history_metrics["history_rows"] or 0)
                summary["active_triples"] = int(history_metrics["active_triples"] or 0)
                pbar.update(1)
            else:
                summary["triples"] = "no refined triples (relation extraction did not run)"
                pbar.update(3)

            self.ctx.report.stage("evolution", StageStatus.IMPLEMENTED, **summary)
            pbar.set_postfix_str("Done")
        finally:
            pbar.close()

        LOGGER.info("=== Phase 3 : Evolution Complete ===")
