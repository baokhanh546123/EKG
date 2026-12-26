"""NER confidence calibration and confidence based filtering."""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from eskg.model.config import Config
from eskg.utils.io import read_json, write_json
from eskg.utils.log import LOGGER


def calibrate_ner_thresholds(mentions: DataFrame, config: Config) -> Tuple[Dict[str, float], float]:
    q = float(config.ner_conf_quantile)
    valid = mentions.filter(F.col("confidence").isNotNull() & ~F.isnan("confidence"))
    per_label = (
        valid.groupBy("label")
        .agg(
            F.count("*").alias("n"),
            F.percentile_approx("confidence", q, 10000).alias("q"),
        )
        .collect()
    )
    overall = valid.agg(F.percentile_approx("confidence", q, 10000).alias("q")).first()["q"]
    if overall is None:
        raise RuntimeError("Cannot calibrate NER thresholds: no mentions with confidence")

    step = float(config.ner_conf_step)

    def snap(value: float) -> float:
        value = min(max(float(value), config.ner_conf_floor), config.ner_conf_cap)
        return round(round(value / step) * step, 2)

    thresholds = {row["label"]: snap(row["q"] if row["n"] >= config.ner_conf_min_n else overall) for row in per_label}
    return thresholds, snap(overall)


def resolve_ner_thresholds(config: Config, mentions: Optional[DataFrame]) -> Dict[str, object]:
    cached = getattr(config, "_ner_info", None)
    if cached is not None:
        return cached

    path = os.path.join(config.output_dir, "ner_thresholds.json")
    given = config.ner_confidence_thresholds is not None
    must_calibrate = bool(config.ner_conf_mode) or not given

    if not must_calibrate:
        thresholds, default, source = (
            dict(config.ner_confidence_thresholds),
            float(config.ner_confidence_default),
            "user",
        )
    elif not config.ner_conf_mode and os.path.exists(path):
        saved = read_json(path)
        thresholds = {k: float(v) for k, v in saved["thresholds"].items()}
        default, source = float(saved["default"]), "sample_quantile_saved"
    elif mentions is not None:
        thresholds, default = calibrate_ner_thresholds(mentions, config)
        source = "sample_quantile"
        write_json(
            path,
            {
                "thresholds": thresholds,
                "default": default,
                "quantile": config.ner_conf_quantile,
            },
        )
    else:
        raise RuntimeError("NER thresholds must be calibrated but no mentions or saved file are available")

    config._ner_thr = thresholds
    config._ner_default = default
    config.ner_threshold_source = source
    info = {"source": source, "thresholds": thresholds, "default": default}
    config._ner_info = info
    LOGGER.info("NER confidence thresholds (%s): default=%.2f %s", source, default, thresholds)
    return info


def ner_threshold_expr(config: Config, type_col: str = "label"):
    thresholds = getattr(config, "_ner_thr", None)
    if thresholds is None:
        raise RuntimeError("NER thresholds not resolved; call resolve_ner_thresholds first")
    default = F.lit(float(getattr(config, "_ner_default", config.ner_confidence_default)))
    if not thresholds:
        return default
    items = []
    for label, value in thresholds.items():
        items.extend([F.lit(label), F.lit(float(value))])
    return F.coalesce(F.create_map(*items)[F.col(type_col)], default)


def ner_confidence_ok(config: Config, confidence_col: str = "confidence", type_col: str = "label"):
    conf = F.col(confidence_col)
    return conf.isNotNull() & ~F.isnan(conf) & (conf >= ner_threshold_expr(config, type_col))


class ConfidenceFilter:
    def __init__(self, config: Config):
        self.config = config

    def _threshold_column(self):
        return ner_threshold_expr(self.config)

    def filter_mentions(self, mentions: DataFrame) -> Tuple[DataFrame, DataFrame]:
        df = mentions.withColumn("confidence_threshold", self._threshold_column())
        status = (
            F.when(
                F.col("confidence").isNull() | F.isnan("confidence"),
                F.lit("confidence_missing"),
            )
            .when(F.col("confidence") >= F.col("confidence_threshold"), F.lit("passed"))
            .otherwise(F.lit("below_threshold"))
        )
        df = df.withColumn("confidence_status", status).withColumn(
            "threshold_kind",
            F.lit(getattr(self.config, "ner_threshold_source", "unknown")),
        )
        if self.config.drop_mentions_below_threshold:
            rejected = df.filter(F.col("confidence_status") != "passed").withColumn(
                "rejection_reason",
                F.when(
                    F.col("confidence_status") == "confidence_missing",
                    F.lit("ner_confidence_missing"),
                ).otherwise(F.lit("ner_confidence_below_threshold")),
            )
            kept = df.filter(F.col("confidence_status") == "passed")
        else:
            rejected = df.filter(F.lit(False)).withColumn("rejection_reason", F.lit(None).cast("string"))
            kept = df
        return kept, rejected

    def filter_triples(self, triples: DataFrame, kept_mentions: DataFrame) -> Tuple[DataFrame, DataFrame]:
        valid_ids = kept_mentions.select(F.col("mention_id").alias("_kept_id"))
        with_subject = triples.join(
            valid_ids.withColumnRenamed("_kept_id", "_s_ok"),
            F.col("subject_mention_id") == F.col("_s_ok"),
            "left",
        )
        with_both = with_subject.join(
            valid_ids.withColumnRenamed("_kept_id", "_o_ok"),
            F.col("object_mention_id") == F.col("_o_ok"),
            "left",
        )
        threshold = float(self.config.relation_min_sequence_probability)
        reason = (
            F.when(
                F.col("_s_ok").isNull() | F.col("_o_ok").isNull(),
                F.lit("endpoint_mention_rejected"),
            )
            .when(
                F.col("sequence_probability").isNull() | F.isnan("sequence_probability"),
                F.lit("invalid_relation_probability"),
            )
            .when(
                F.col("sequence_probability") < threshold,
                F.lit("relation_probability_below_threshold"),
            )
        )
        tagged = (
            with_both.withColumn("rejection_reason", reason)
            .withColumn("relation_threshold", F.lit(threshold))
            .withColumn("threshold_kind", F.lit("heuristic_uncalibrated"))
        )
        kept = tagged.filter(F.col("rejection_reason").isNull()).drop("_s_ok", "_o_ok", "rejection_reason")
        rejected = tagged.filter(F.col("rejection_reason").isNotNull()).drop("_s_ok", "_o_ok")
        return kept, rejected
