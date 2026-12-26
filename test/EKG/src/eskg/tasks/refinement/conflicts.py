"""Functional and asymmetric predicate conflict detection."""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from eskg.model.config import Config


class ConflictDetector:
    def __init__(self, config: Config):
        self.config = config

    def detect(self, triples: DataFrame) -> DataFrame:
        statement = F.struct(
            "triple_id",
            "object_id",
            "object_name",
            "document_support",
            "max_sequence_probability",
        )
        functional = (
            triples.filter(F.col("predicate").isin(self.config.functional_predicates))
            .groupBy("subject_id", "subject_name", "predicate")
            .agg(
                F.countDistinct("object_id").alias("distinct_values"),
                F.collect_list(statement).alias("statements"),
            )
            .filter(F.col("distinct_values") > 1)
            .select(
                F.sha1(F.concat_ws("|", F.lit("functional"), "subject_id", "predicate")).alias("conflict_id"),
                F.lit("multiple_values_for_functional_predicate").alias("conflict_type"),
                "subject_id",
                "subject_name",
                "predicate",
                F.col("statements"),
                F.transform("statements", lambda s: s["triple_id"]).alias("triple_ids"),
            )
        )
        a = triples.filter(F.col("predicate").isin(self.config.asymmetric_predicates)).alias("a")
        b = triples.filter(F.col("predicate").isin(self.config.asymmetric_predicates)).alias("b")
        inverse = (
            a.join(
                b,
                on=[
                    F.col("a.subject_id") == F.col("b.object_id"),
                    F.col("a.object_id") == F.col("b.subject_id"),
                    F.col("a.predicate") == F.col("b.predicate"),
                ],
            )
            .filter(F.col("a.subject_id") < F.col("a.object_id"))
            .select(
                F.sha1(
                    F.concat_ws(
                        "|",
                        F.lit("inverse"),
                        F.col("a.triple_id"),
                        F.col("b.triple_id"),
                    )
                ).alias("conflict_id"),
                F.lit("inverse_statements_for_asymmetric_predicate").alias("conflict_type"),
                F.col("a.subject_id").alias("subject_id"),
                F.col("a.subject_name").alias("subject_name"),
                F.col("a.predicate").alias("predicate"),
                F.array(
                    F.struct(
                        F.col("a.triple_id").alias("triple_id"),
                        F.col("a.object_id").alias("object_id"),
                        F.col("a.object_name").alias("object_name"),
                        F.col("a.document_support").alias("document_support"),
                        F.col("a.max_sequence_probability").alias("max_sequence_probability"),
                    ),
                    F.struct(
                        F.col("b.triple_id").alias("triple_id"),
                        F.col("b.object_id").alias("object_id"),
                        F.col("b.object_name").alias("object_name"),
                        F.col("b.document_support").alias("document_support"),
                        F.col("b.max_sequence_probability").alias("max_sequence_probability"),
                    ),
                ).alias("statements"),
                F.array(F.col("a.triple_id"), F.col("b.triple_id")).alias("triple_ids"),
            )
        )
        return functional.unionByName(inverse).withColumn("resolution_status", F.lit("unresolved"))
