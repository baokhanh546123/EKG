"""Raw entity table construction."""

from __future__ import annotations

from typing import List

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def mode_by(df: DataFrame, group_cols: List[str], value_col: str, alias: str) -> DataFrame:
    counts = df.groupBy(*group_cols, value_col).agg(F.count("*").alias("_cnt"))
    return counts.groupBy(*group_cols).agg(
        F.max_by(value_col, F.struct(F.col("_cnt"), F.length(value_col), F.col(value_col))).alias(alias)
    )


def build_entity_table(mentions: DataFrame, sentences: DataFrame) -> DataFrame:
    base = mentions.groupBy("entity_id", "coarse_type", "entity_key").agg(
        F.count("*").alias("frequency"),
        F.countDistinct("document_id").alias("document_count"),
    )
    surface = mode_by(mentions, ["entity_id"], "surface", "canonical_surface")
    fine = mode_by(mentions, ["entity_id"], "fine_type", "fine_type")
    context = (
        mentions.select("entity_id", "document_id", "sentence_id")
        .join(
            sentences.select(
                "document_id",
                "sentence_id",
                F.substring("text", 1, 300).alias("sentence_text"),
            ),
            ["document_id", "sentence_id"],
            "left",
        )
        .groupBy("entity_id")
        .agg(F.min_by("sentence_text", F.sha1(F.coalesce("sentence_text", F.lit("")))).alias("context"))
    )
    return base.join(surface, "entity_id").join(fine, "entity_id").join(context, "entity_id", "left")
