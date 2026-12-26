import pytest
from pyspark.sql import functions as F

from eskg.model.config import Config
from eskg.tasks.acquisition.cleaner import TextCleaner
from eskg.tasks.entity.typer import EntityTyper
from eskg.tasks.evolution.store import StoreManager
from eskg.tasks.refinement.confidence import ConfidenceFilter, resolve_ner_thresholds
from eskg.tasks.refinement.conflicts import ConflictDetector
from eskg.tasks.refinement.validator import SchemaValidator

pytestmark = pytest.mark.spark


def test_cleaner_removes_wiki_markup(spark):
    raw = "'''Paris''' is the capital of [[France]].<ref>cite</ref> {{Infobox}} See https://example.org now."
    df = spark.createDataFrame([(raw,)], ["content"])
    out = df.select(TextCleaner(Config()).clean_text(F.col("content")).alias("c")).first()["c"]
    assert out == "Paris is the capital of France. See now."


def _mentions(spark):
    rows = [
        ("d1", "m1", 0, 0, 5, "Obama", "PERSON", 0.9, [1]),
        ("d1", "m2", 0, 20, 26, "Hawaii", "GPE", 0.8, [5]),
        ("d1", "m3", 0, 30, 34, "2008", "DATE", 0.9, [6]),
        ("d1", "m4", 1, 0, 18, "Harvard University", "ORG", 0.3, [1, 2]),
    ]
    cols = ["document_id", "mention_id", "sentence_id", "begin", "end", "text", "label", "confidence", "token_indices"]
    return spark.createDataFrame(rows, cols)


def test_entity_typer_filters_and_types(spark):
    typed = EntityTyper(Config()).apply(_mentions(spark))
    got = {r["text"]: (r["coarse_type"], r["fine_type"], r["typing_method"]) for r in typed.collect()}
    assert "2008" not in got
    assert got["Obama"] == ("PER", "Person", "ner_label_only")
    assert got["Hawaii"][0] == "LOC"
    assert got["Harvard University"] == ("ORG", "EducationalInstitution", "rule_based")


def test_confidence_filter_uses_per_label_thresholds(spark):
    cfg = Config(ner_confidence_thresholds={"PERSON": 0.5, "GPE": 0.5, "ORG": 0.5}, ner_confidence_default=0.5)
    typed = EntityTyper(cfg).apply(_mentions(spark))
    resolve_ner_thresholds(cfg, typed)
    kept, rejected = ConfidenceFilter(cfg).filter_mentions(typed)
    assert sorted(r["text"] for r in kept.collect()) == ["Hawaii", "Obama"]
    assert [r["text"] for r in rejected.collect()] == ["Harvard University"]


def _triples(spark):
    rows = [
        ("t1", "PER::a", "A", "place of birth", "LOC::x", "X", "PER", "LOC", "Person", ["e"], 2, 0.9),
        ("t2", "PER::a", "A", "place of birth", "LOC::y", "Y", "PER", "LOC", "Person", ["e"], 1, 0.8),
        ("t3", "PER::b", "B", "place of birth", "ORG::z", "Z", "PER", "ORG", "Person", ["e"], 1, 0.8),
        ("t4", "PER::c", "C", "made up predicate", "LOC::x", "X", "PER", "LOC", "Person", ["e"], 1, 0.8),
    ]
    cols = [
        "triple_id",
        "subject_id",
        "subject_name",
        "predicate",
        "object_id",
        "object_name",
        "subject_type",
        "object_type",
        "subject_fine_type",
        "evidence",
        "document_support",
        "max_sequence_probability",
    ]
    return spark.createDataFrame(rows, cols)


def test_schema_validator_quarantines_violations(spark):
    valid, quarantined = SchemaValidator(spark, Config()).validate(_triples(spark))
    assert {r["triple_id"] for r in valid.collect()} == {"t1", "t2"}
    reasons = {r["triple_id"]: r["validation_errors"] for r in quarantined.collect()}
    assert "range_violation" in reasons["t3"]
    assert "predicate_not_in_ontology" in reasons["t4"]


def test_conflict_detector_flags_functional_predicate(spark):
    valid, _ = SchemaValidator(spark, Config()).validate(_triples(spark))
    conflicts = ConflictDetector(Config()).detect(valid).collect()
    assert len(conflicts) == 1
    assert conflicts[0]["conflict_type"] == "multiple_values_for_functional_predicate"
    assert sorted(conflicts[0]["triple_ids"]) == ["t1", "t2"]


def test_store_merge_replaces_documents_by_id(spark, tmp_path):
    store = StoreManager(spark, str(tmp_path))
    first = spark.createDataFrame([("1", "a"), ("2", "b")], ["document_id", "v"])
    store.merge_table("docs", first, [])
    update = spark.createDataFrame([("2", "b2"), ("3", "c")], ["document_id", "v"])
    merged = store.merge_table("docs", update, ["2"])
    assert {(r["document_id"], r["v"]) for r in merged.collect()} == {("1", "a"), ("2", "b2"), ("3", "c")}
