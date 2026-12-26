"""Gephi node and edge CSV export."""

from __future__ import annotations

import os
from typing import Dict

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from eskg.utils.log import LOGGER


class GraphExporter:
    def __init__(self, spark: SparkSession, out_dir: str):
        self.spark = spark
        self.out_dir = out_dir

    def export(self, entities: DataFrame, triples: DataFrame) -> Dict[str, object]:
        predicate_mapping = {
            "located in the administrative territorial entity": "locatedIn",
            "located in": "locatedIn",
            "is located in": "locatedIn",
            "place of birth": "bornIn",
            "was born in": "bornIn",
            "born in": "bornIn",
            "employer": "employedBy",
            "works for": "employedBy",
            "member of": "memberOf",
            "founded by": "foundedBy",
            "part of": "partOf",
            "published": "published",
        }

        mapping_expr = F.create_map(
            *[item for key, value in predicate_mapping.items() for item in (F.lit(key), F.lit(value))]
        )

        normalized_triples = (
            triples.withColumn("_predicate_normalized", F.lower(F.trim(F.col("predicate"))))
            .withColumn(
                "predicate",
                F.coalesce(
                    mapping_expr[F.col("_predicate_normalized")],
                    F.col("_predicate_normalized"),
                ),
            )
            .drop("_predicate_normalized")
            .filter(F.col("predicate").isNotNull() & (F.length(F.col("predicate")) > 0))
        )

        edges = normalized_triples.select(
            F.col("subject_id").alias("Source"),
            F.col("object_id").alias("Target"),
            F.col("predicate").alias("Label"),
            F.col("document_support").alias("Weight"),
            "triple_id",
            "conflict_flag",
        )
        degree = (
            edges.select(F.col("Source").alias("entity_id"))
            .unionByName(edges.select(F.col("Target").alias("entity_id")))
            .groupBy("entity_id")
            .agg(F.count("*").alias("degree"))
        )

        nodes = (
            entities.join(degree, "entity_id", "left")
            .withColumn("degree", F.coalesce(F.col("degree"), F.lit(0)))
            .select(
                F.col("entity_id").alias("Id"),
                F.col("canonical_name").alias("Label"),
                F.col("entity_type").alias("Type"),
                "fine_type",
                "frequency",
                "document_count",
                "degree",
            )
        )

        isolated_nodes = nodes.filter(F.col("degree") == 0)
        connected_nodes = nodes.filter(F.col("degree") > 0)

        valid_node_ids = connected_nodes.select(F.col("Id").alias("entity_id")).dropDuplicates(["entity_id"])

        valid_edges = (
            edges.alias("e")
            .join(
                valid_node_ids.select(F.col("entity_id").alias("source_id")).alias("s"),
                F.col("e.Source") == F.col("s.source_id"),
                "inner",
            )
            .join(
                valid_node_ids.select(F.col("entity_id").alias("target_id")).alias("t"),
                F.col("e.Target") == F.col("t.target_id"),
                "inner",
            )
            .select("e.*")
        )

        node_stats = nodes.agg(
            F.count("*").alias("total_nodes"),
            F.sum(F.when(F.col("degree") == 0, 1).otherwise(0)).alias("isolated_nodes"),
            F.sum(F.when(F.col("degree") > 0, 1).otherwise(0)).alias("connected_nodes"),
            F.avg("degree").alias("avg_degree"),
            F.max("degree").alias("max_degree"),
        ).first()

        total_nodes = int(node_stats["total_nodes"] or 0)
        isolated_count = int(node_stats["isolated_nodes"] or 0)
        connected_count = int(node_stats["connected_nodes"] or 0)

        isolated_ratio = isolated_count / total_nodes * 100 if total_nodes > 0 else 0.0

        gephi_dir = os.path.join(self.out_dir, "gephi")

        isolated_nodes.coalesce(1).write.mode("overwrite").option("header", True).csv(
            os.path.join(gephi_dir, "isolated_nodes")
        )

        connected_nodes.coalesce(1).write.mode("overwrite").option("header", True).csv(os.path.join(gephi_dir, "nodes"))

        valid_edges.coalesce(1).write.mode("overwrite").option("header", True).csv(os.path.join(gephi_dir, "edges"))

        total_edges = edges.count()
        valid_edge_count = valid_edges.count()
        invalid_edge_count = total_edges - valid_edge_count

        LOGGER.info(
            "GraphExporter: Edge validation completed. Total: %d, Invalid: %d, Retained: %d",
            total_edges,
            invalid_edge_count,
            valid_edge_count,
        )

        return {
            "nodes_before_filtering": total_nodes,
            "isolated_nodes_removed": isolated_count,
            "isolated_ratio_percent": round(isolated_ratio, 2),
            "nodes": connected_count,
            "connected_nodes": connected_count,
            "avg_degree": node_stats["avg_degree"],
            "max_degree": node_stats["max_degree"],
            "edges_before_validation": total_edges,
            "invalid_edges_removed": invalid_edge_count,
            "edges": valid_edge_count,
        }
