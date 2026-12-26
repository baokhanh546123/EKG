import glob
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from eskg.jobs.pipeline import ESKGPipeline
from eskg.model.config import Config
from tests.fixtures.fake_nlp_worker import TEXT

pytestmark = pytest.mark.spark

FAKE_WORKER = Path(__file__).resolve().parents[1] / "fixtures" / "fake_nlp_worker.py"
DOC_IDS = ["1", "2", "3"]


def _seed_sample(out: Path) -> None:
    sample = out / "sample"
    sample.mkdir(parents=True)
    table = pa.table(
        {
            "document_id": DOC_IDS,
            "title": [f"Doc {i}" for i in DOC_IDS],
            "source_link": [f"https://example.org/{i}" for i in DOC_IDS],
            "content": [TEXT] * len(DOC_IDS),
        }
    )
    pq.write_table(table, sample / "part-00000.parquet")
    manifest = {"document_ids": DOC_IDS, "missing_ids_from_source": [], "sampled_documents_written": len(DOC_IDS)}
    (out / "sample_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _config(out: Path, snapshot: str) -> Config:
    return Config(
        output_dir=str(out),
        snapshot_id=snapshot,
        reuse_existing_sample=True,
        min_chars=20,
        max_chars=100_000,
        nlp_docs_per_batch=2,
        nlp_worker_script=str(FAKE_WORKER),
        driver_memory="2g",
        nlp_worker_memory="2g",
        spark_partitions=2,
        relation_backend="dep",
        coref_backend="rule",
        enable_semantic_resolution=False,
        ner_confidence_thresholds={"PERSON": 0.5, "GPE": 0.5, "ORG": 0.5},
        ner_confidence_default=0.5,
    )


def _report(out: Path, snapshot: str) -> dict:
    return json.loads((out / "runs" / snapshot / "run_report.json").read_text(encoding="utf-8"))


def test_pipeline_runs_all_phases_and_resumes_without_changes(tmp_path):
    out = tmp_path / "out"
    _seed_sample(out)

    ESKGPipeline(_config(out, "S1")).run()

    stages = _report(out, "S1")["stages"]
    assert stages["change_detection"]["new"] == len(DOC_IDS)
    assert stages["nlp_execution"]["status"] == "implemented"
    assert stages["relation_extraction"]["backend"] == "dep"
    assert stages["refinement"]["status"] == "implemented"
    assert stages["evolution"]["status"] == "implemented"

    nodes = pd.concat(pd.read_csv(p) for p in glob.glob(str(out / "refined" / "gephi" / "nodes" / "part-*.csv")))
    edges = pd.concat(pd.read_csv(p) for p in glob.glob(str(out / "refined" / "gephi" / "edges" / "part-*.csv")))
    assert sorted(nodes["Label"]) == ["Harvard University", "Hawaii", "Obama"]
    assert sorted(edges["Label"]) == ["bornIn", "educated at"]
    assert (edges["Weight"] == len(DOC_IDS)).all()

    ESKGPipeline(_config(out, "S2")).run()
    second = _report(out, "S2")["stages"]
    assert second["change_detection"]["unchanged"] == len(DOC_IDS)
    assert second["change_detection"]["new"] == 0
    assert second["evolution"]["status"] == "implemented"
