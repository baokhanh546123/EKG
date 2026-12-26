"""Coreference backend selection and the Spark resolver."""

from __future__ import annotations

import time
from typing import Tuple

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

from eskg.model.config import Config
from eskg.tasks.coref.rules import coref_cluster_document
from eskg.utils.deps import import_optional
from eskg.utils.log import LOGGER


def resolve_coref_backend(config: "Config") -> Tuple[str, str, str]:
    backend = config.coref_backend
    if backend == "none":
        return "none", "cpu", "configured"
    cuda = False
    try:
        import torch

        cuda = torch.cuda.is_available()
    except ImportError:
        pass
    device = config.coref_device
    if device == "auto":
        device = "cuda" if cuda else "cpu"
    elif device == "cuda" and not cuda:
        device = "cpu"
    if backend == "auto":
        if device == "cuda":
            try:
                import fastcoref  # noqa: F401
            except ImportError:
                return "rule", "cpu", "CUDA available but fastcoref not installed"
            return "fastcoref", "cuda", "CUDA available"
        return (
            "rule",
            "cpu",
            "no CUDA device: rule-based antecedent ranking + MinHash LSH + HAC",
        )
    if backend == "fastcoref":
        return "fastcoref", device, "configured"
    return "rule", "cpu", "configured"


class CorefResolver:
    def __init__(self, config: Config):
        self.config = config
        self.backend, self.device, self.reason = resolve_coref_backend(config)

    def available(self) -> bool:
        if self.backend == "rule":
            return True
        if self.backend != "fastcoref":
            return False
        try:
            import fastcoref  # noqa: F401

            return True
        except ImportError:
            return False

    def run(self, documents: DataFrame, mentions: DataFrame) -> DataFrame:
        if self.backend == "fastcoref":
            return self._run_fastcoref(documents)
        if self.backend == "rule":
            return self._run_rule_based(mentions)
        raise RuntimeError("coref_backend resolved to 'none'")

    def _run_rule_based(self, mentions: DataFrame) -> DataFrame:
        cfg = self.config
        params = {
            "num_perm": cfg.coref_num_perm,
            "bands": cfg.coref_lsh_bands,
            "seed": cfg.seed,
            "min_score": cfg.coref_min_antecedent_score,
            "max_antecedents": cfg.coref_max_antecedents,
            "hac_distance": cfg.coref_hac_distance,
        }
        schema = T.StructType(
            [
                T.StructField("document_id", T.StringType()),
                T.StructField("cluster_id", T.IntegerType()),
                T.StructField("span_begin", T.IntegerType()),
                T.StructField("span_end", T.IntegerType()),
            ]
        )

        def cluster_group(pdf):
            return coref_cluster_document(pdf, params)

        return (
            mentions.select(
                "document_id",
                "sentence_id",
                "begin",
                "end",
                "entity_key",
                "coarse_type",
            )
            .groupBy("document_id")
            .applyInPandas(cluster_group, schema)
        )

    def _run_fastcoref(self, documents: DataFrame) -> DataFrame:
        import_optional("fastcoref", "coreference resolution")

        device = self.device
        max_docs_per_batch = 16
        max_tokens_in_batch = 256

        schema = T.StructType(
            [
                T.StructField("document_id", T.StringType(), True),
                T.StructField("cluster_id", T.IntegerType(), True),
                T.StructField("span_begin", T.IntegerType(), True),
                T.StructField("span_end", T.IntegerType(), True),
            ]
        )

        def partition_fn(iterator):
            import gc

            import pandas as pd
            import torch
            from fastcoref import FCoref

            model = FCoref(device=device)

            columns = [
                "document_id",
                "cluster_id",
                "span_begin",
                "span_end",
            ]

            try:
                for pdf in iterator:
                    if pdf.empty:
                        continue

                    document_ids = pdf["document_id"].tolist()
                    texts = pdf["clean_content"].fillna("").astype(str).tolist()

                    for start in range(0, len(texts), max_docs_per_batch):
                        batch_ids = document_ids[start : start + max_docs_per_batch]
                        batch_texts = texts[start : start + max_docs_per_batch]

                        valid = [(doc_id, text) for doc_id, text in zip(batch_ids, batch_texts) if text.strip()]

                        if not valid:
                            continue

                        valid_ids = [item[0] for item in valid]
                        valid_texts = [item[1] for item in valid]

                        predictions = model.predict(
                            texts=valid_texts,
                            max_tokens_in_batch=max_tokens_in_batch,
                        )

                        rows = []

                        try:
                            if predictions is None:
                                LOGGER.warning(
                                    "FastCoref returned None predictions for batch starting at %s",
                                    start,
                                )
                                continue

                            # If predictions is a single object and not a list, wrap it
                            if not isinstance(predictions, list):
                                predictions = [predictions]

                            for doc_id, prediction in zip(valid_ids, predictions):
                                if prediction is None:
                                    LOGGER.warning(
                                        "FastCoref returned None prediction: document_id=%s",
                                        doc_id,
                                    )
                                    continue

                                clusters = prediction.get_clusters(as_strings=False)

                                if clusters is None:
                                    LOGGER.warning(
                                        "FastCoref returned None clusters: document_id=%s",
                                        doc_id,
                                    )
                                    continue

                                for cluster_id, cluster in enumerate(clusters):
                                    if cluster is None:
                                        LOGGER.warning(
                                            "Invalid cluster: document_id=%s cluster_id=%s",
                                            doc_id,
                                            cluster_id,
                                        )
                                        continue

                                    for span in cluster:
                                        if span is None:
                                            continue

                                        if not isinstance(span, (tuple, list)):
                                            continue

                                        if len(span) != 2:
                                            continue

                                        begin, end = span

                                        if begin is None or end is None:
                                            continue

                                        try:
                                            begin = int(begin)
                                            end = int(end)
                                        except (TypeError, ValueError, OverflowError):
                                            continue

                                        if begin < 0 or end <= begin:
                                            continue

                                        rows.append(
                                            (
                                                str(doc_id),
                                                int(cluster_id),
                                                begin,
                                                end,
                                            )
                                        )

                                if hasattr(prediction, "release_logits"):
                                    prediction.release_logits()

                        finally:
                            del predictions

                        if rows:
                            output = pd.DataFrame(
                                rows,
                                columns=columns,
                            ).astype(
                                {
                                    "document_id": "object",
                                    "cluster_id": "int32",
                                    "span_begin": "int32",
                                    "span_end": "int32",
                                }
                            )

                            yield output

                        del rows
                        del valid
                        del valid_ids
                        del valid_texts
                        del batch_ids
                        del batch_texts

                        gc.collect()

                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

            finally:
                del model
                gc.collect()

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        gpu_documents = documents.select("document_id", "clean_content").coalesce(1)

        return gpu_documents.mapInPandas(
            partition_fn,
            schema=schema,
        )

    @staticmethod
    def attach(mentions: DataFrame, clusters: DataFrame) -> DataFrame:
        LOGGER.info("CorefResolver: Initializing coreference attachment process...")
        t0 = time.perf_counter()
        joined = mentions.alias("m").join(
            clusters.alias("c"),
            on=[
                F.col("m.document_id") == F.col("c.document_id"),
                F.col("m.begin") < F.col("c.span_end"),
                (F.col("m.end") + 1) > F.col("c.span_begin"),
            ],
            how="left",
        )
        overlap = F.least(F.col("m.end") + 1, F.col("c.span_end")) - F.greatest(F.col("m.begin"), F.col("c.span_begin"))
        ranked = joined.withColumn("_overlap", overlap).withColumn(
            "_rank",
            F.row_number().over(
                Window.partitionBy("m.mention_id").orderBy(
                    F.col("_overlap").desc_nulls_last(),
                    F.col("c.cluster_id").asc_nulls_last(),
                )
            ),
        )
        selected = ranked.filter(F.col("_rank") == 1)
        columns = [F.col(f"m.{name}") for name in mentions.columns]
        columns.append(
            F.when(
                F.col("c.cluster_id").isNotNull(),
                F.concat_ws(":", F.col("m.document_id"), F.col("c.cluster_id").cast("string")),
            ).alias("coref_cluster")
        )
        output_df = selected.select(*columns)
        LOGGER.info(
            "CorefResolver: Attachment transformation graph constructed in %.4f seconds",
            time.perf_counter() - t0,
        )
        return output_df
