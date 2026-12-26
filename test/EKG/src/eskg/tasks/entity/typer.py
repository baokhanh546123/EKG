"""Coarse and fine entity typing of NER mentions."""

from __future__ import annotations

from typing import Dict, List, Tuple

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from eskg.model.config import Config
from eskg.model.constants import DEFAULT_FINE_TYPE_RULES, FINE_TYPE_DEFAULTS
from eskg.utils.io import read_json
from eskg.utils.text import key_udf, surface_udf


def load_fine_type_rules(config: Config) -> Dict[str, List[Tuple[str, str]]]:
    if not config.fine_type_rules_path:
        return DEFAULT_FINE_TYPE_RULES
    payload = read_json(config.fine_type_rules_path)
    return {label: [(item[0], item[1]) for item in rules] for label, rules in payload.items()}


class EntityTyper:
    def __init__(self, config: Config):
        self.config = config
        self.rules = load_fine_type_rules(config)

    def apply(self, mentions: DataFrame) -> DataFrame:
        NON_ENTITY_ONTO_LABELS = {
            "CARDINAL",
            "ORDINAL",
            "QUANTITY",
            "PERCENT",
            "MONEY",
            "TIME",
            "DATE",
        }

        ONTO_TO_COARSE = {
            "PERSON": "PER",
            "PER": "PER",
            "ORG": "ORG",
            "GPE": "LOC",
            "LOC": "LOC",
            "FAC": "LOC",
            "NORP": "MISC",
            "EVENT": "MISC",
            "WORK_OF_ART": "MISC",
            "LAW": "MISC",
            "LANGUAGE": "MISC",
            "PRODUCT": "MISC",
            "DATE": "MISC",
            "TIME": "MISC",
            "PERCENT": "MISC",
            "MONEY": "MISC",
            "QUANTITY": "MISC",
            "ORDINAL": "MISC",
            "CARDINAL": "MISC",
            "MISC": "MISC",
        }
        df = mentions.filter(~F.col("label").isin(list(NON_ENTITY_ONTO_LABELS)))

        df = df.withColumn("surface", surface_udf(F.col("text")))
        df = df.withColumn("entity_key", key_udf(F.col("text")))

        df = df.filter(F.col("entity_key").isNotNull() & (F.length("entity_key") >= self.config.min_mention_chars))

        onto_items = []
        for k, v in ONTO_TO_COARSE.items():
            onto_items.extend([F.lit(k), F.lit(v)])
        onto_map = F.create_map(*onto_items)
        df = df.withColumn("coarse_type", F.coalesce(onto_map[F.col("label")], F.lit("MISC")))

        ambiguous_loc = (
            (F.col("coarse_type") == "LOC")
            & (
                (F.length(F.col("entity_key")) <= 2)
                | F.col("entity_key").isin(
                    "st",
                    "st.",
                    "us",
                    "u.s",
                    "u.s.",
                    "uk",
                    "ny",
                    "la",
                    "dc",
                    "ca",
                    "tx",
                    "fl",
                    "wa",
                    "pa",
                    "il",
                    "oh",
                    "nc",
                    "ga",
                )
                | F.col("entity_key").rlike(r"^\d+[a-z]*$")
            )
            & (F.size(F.split(F.trim(F.col("surface")), r"\s+")) < 2)
        )
        df = df.withColumn(
            "_loc_reject",
            F.when(ambiguous_loc, F.lit(True)).otherwise(F.lit(False)),
        )
        df = df.filter(~F.col("_loc_reject")).drop("_loc_reject")

        default_col = F.col("coarse_type")
        for coarse, fine in FINE_TYPE_DEFAULTS.items():
            default_col = F.when(F.col("coarse_type") == coarse, F.lit(fine)).otherwise(default_col)

        rule_col = None
        for coarse, pairs in self.rules.items():
            for pattern, fine in pairs:
                condition = (F.col("coarse_type") == coarse) & F.lower(F.col("surface")).rlike(pattern)
                rule_col = F.when(condition, F.lit(fine)) if rule_col is None else rule_col.when(condition, F.lit(fine))
        fine_col = default_col if rule_col is None else rule_col.otherwise(default_col)
        df = df.withColumn("fine_type", fine_col)
        df = df.withColumn(
            "typing_method",
            F.when(F.col("fine_type") != default_col, F.lit("rule_based")).otherwise(F.lit("ner_label_only")),
        )
        df = df.withColumn(
            "entity_id",
            F.concat_ws("::", F.col("coarse_type"), F.col("entity_key")),
        )
        return df
