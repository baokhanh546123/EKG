"""Ontology domain and range validation with quarantine."""

from __future__ import annotations

from typing import Dict, List, Tuple

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

from eskg.model.config import Config
from eskg.model.constants import DEFAULT_ONTOLOGY
from eskg.utils.io import read_json


def load_ontology(config: Config) -> Dict[str, Dict[str, List[str]]]:
    if config.ontology_path:
        return read_json(config.ontology_path)
    return DEFAULT_ONTOLOGY


class SchemaValidator:
    def __init__(self, spark: SparkSession, config: Config):
        self.spark = spark
        self.config = config
        self.ontology = load_ontology(config)

    def ontology_frame(self) -> DataFrame:
        rows = [(p, spec["domain"], spec["range"]) for p, spec in self.ontology.items()]
        schema = T.StructType(
            [
                T.StructField("predicate", T.StringType()),
                T.StructField("domain_types", T.ArrayType(T.StringType())),
                T.StructField("range_types", T.ArrayType(T.StringType())),
            ]
        )
        return self.spark.createDataFrame(rows, schema)

    def validate(self, triples: DataFrame) -> Tuple[DataFrame, DataFrame]:
        ontology = F.broadcast(self.ontology_frame())
        df = triples.join(ontology, "predicate", "left")

        fine_allowed = {p: s["domain_fine"] for p, s in self.ontology.items() if "domain_fine" in s}
        has_fine = "subject_fine_type" in triples.columns

        # Chính xác hơn theo từng predicate:
        domain_fine_err = F.lit(None)
        if has_fine:
            for pred, allowed in fine_allowed.items():
                domain_fine_err = F.when(
                    (F.col("predicate") == pred) & ~F.col("subject_fine_type").isin(allowed),
                    F.lit("domain_fine_violation"),
                ).otherwise(domain_fine_err)

        errors = F.array_compact(
            F.array(
                F.when(
                    F.col("subject_id").isNull() | F.col("object_id").isNull() | F.col("predicate").isNull(),
                    F.lit("malformed_triple"),
                ),
                F.when(F.col("subject_id") == F.col("object_id"), F.lit("self_loop")),
                F.when(F.col("domain_types").isNull(), F.lit("predicate_not_in_ontology")),
                F.when(
                    F.col("domain_types").isNotNull() & ~F.array_contains("domain_types", F.col("subject_type")),
                    F.lit("domain_violation"),
                ),
                F.when(
                    F.col("range_types").isNotNull() & ~F.array_contains("range_types", F.col("object_type")),
                    F.lit("range_violation"),
                ),
                F.when(F.size("evidence") == 0, F.lit("missing_evidence")),
                domain_fine_err,
            )
        )

        df = df.withColumn("validation_errors", errors)
        blocking = F.size("validation_errors") > 0
        if self.config.unknown_predicate_policy == "flag":
            blocking = ~F.array_contains("validation_errors", F.lit("predicate_not_in_ontology")) & (
                F.size("validation_errors") > 0
            )

        df = df.withColumn(
            "validation_status",
            F.when(blocking, F.lit("quarantined")).otherwise(F.lit("valid")),
        )
        valid = df.filter(F.col("validation_status") == "valid")
        quarantined = df.filter(F.col("validation_status") == "quarantined")
        return valid, quarantined
