from __future__ import annotations

import os
from dataclasses import asdict

from eskg.jobs.acquisition import AcquisitionJob
from eskg.jobs.context import PipelineContext
from eskg.jobs.evolution import EvolutionJob
from eskg.jobs.refinement import RefinementJob
from eskg.model.config import Config
from eskg.model.constants import CAPABILITIES
from eskg.model.status import RunReport
from eskg.tasks.evolution.store import StoreManager
from eskg.utils.io import utc_now_iso, write_json
from eskg.utils.log import LOGGER
from eskg.utils.monitor import ResourceMonitor
from eskg.utils.spark import shutdown_spark, start_spark


class ESKGPipeline:
    def __init__(self, config: Config):
        self.config = config
        self.ctx = PipelineContext(config)

    @property
    def report(self) -> RunReport:
        return self.ctx.report

    def run(self) -> None:
        ctx = self.ctx
        cfg = ctx.config
        cfg.validate()
        os.makedirs(cfg.output_dir, exist_ok=True)
        write_json(
            os.path.join(ctx.run_dir, "config.json"),
            {**asdict(cfg), "hf_token": "***" if cfg.hf_token else None},
        )
        ctx.report.set("snapshot_id", ctx.snapshot_id)
        ctx.report.set("capabilities", CAPABILITIES)
        phases = cfg.phases()
        ctx.spark = start_spark(cfg)
        ctx.store = StoreManager(ctx.spark, cfg.resolved_store_dir())
        ctx.monitor = ResourceMonitor(ctx.spark) if cfg.monitor_resources else None
        if ctx.monitor:
            ctx.monitor.start()
        try:
            if "1" in phases:
                AcquisitionJob(ctx).run()
            if "2" in phases:
                RefinementJob(ctx).run()
            if "3" in phases:
                EvolutionJob(ctx).run()
        except Exception as exc:
            LOGGER.exception("Pipeline failed")
            ctx.report.set("error", f"{type(exc).__name__}: {exc}")
            raise
        finally:
            if ctx.monitor:
                ctx.report.set("resources", ctx.monitor.stop())
            shutdown_spark(ctx.spark)
            ctx.spark = None

        ctx.report.set("finished_at", utc_now_iso())
