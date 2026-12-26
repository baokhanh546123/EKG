"""Spark schemas and column lists shared across tasks."""

from __future__ import annotations

from pyspark.sql import types as T

RELATION_PREDICTION_SCHEMA = T.StructType(
    [
        T.StructField("document_id", T.StringType()),
        T.StructField("sentence_id", T.IntegerType()),
        T.StructField("head", T.StringType()),
        T.StructField("relation", T.StringType()),
        T.StructField("tail", T.StringType()),
        T.StructField("sequence_probability", T.DoubleType()),
    ]
)


MAPPING_SCHEMA = T.StructType(
    [
        T.StructField("entity_id", T.StringType()),
        T.StructField("canonical_id", T.StringType()),
        T.StructField("resolution_methods", T.ArrayType(T.StringType())),
        T.StructField("resolution_score", T.DoubleType()),
    ]
)


CHANGELOG_SCHEMA = T.StructType(
    [
        T.StructField("snapshot_id", T.StringType()),
        T.StructField("object_type", T.StringType()),
        T.StructField("object_id", T.StringType()),
        T.StructField("change_type", T.StringType()),
        T.StructField("detail", T.StringType()),
        T.StructField("recorded_at", T.StringType()),
    ]
)


REGISTRY_COLUMNS = [
    "document_id",
    "title",
    "source_link",
    "content_hash",
    "pipeline_fingerprint",
    "status",
    "first_seen_snapshot",
    "last_seen_snapshot",
    "last_changed_snapshot",
    "version_count",
    "removed_in_snapshot",
    "removal_reason",
]
