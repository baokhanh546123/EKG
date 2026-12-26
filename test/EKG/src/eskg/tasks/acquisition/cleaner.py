"""Wikipedia markup cleaning and document quality statistics."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from eskg.model.config import Config

_ENTITY_MAP = {
    "&nbsp;": " ",
    "&amp;": "&",
    "&lt;": "<",
    "&gt;": ">",
    "&quot;": '"',
    "&apos;": "'",
    "&ndash;": "-",
    "&mdash;": "-",
}


URL_PATTERN = r"https?://[^\s<>\]\)\"'|}]+"


REF_TAG_PATTERN = r"(?s)<ref[^>/]*>(.*?)</ref>"


CITE_TEMPLATE_PATTERN = r"(?s)\{\{\s*[Cc]ite[^{}]*\}\}"


CITATION_MARKER_PATTERN = r"\[(?:\d{1,3}|citation needed|[Nn]ote \d+)\]"


DOI_PATTERN = r"\b10\.\d{4,9}/[^\s<>\"']+"


ISBN_PATTERN = r"\bISBN(?:-1[03])?:?\s*([0-9Xx][0-9\- ]{8,16}[0-9Xx])"


class TextCleaner:
    def __init__(self, config: Config):
        self.config = config

    @staticmethod
    def _sql_regex(pattern: str) -> str:
        return pattern.replace("\\", "\\\\").replace("'", "\\'")

    def _extract_all(self, source: str, pattern: str, group: int = 0):
        return F.expr(f"regexp_extract_all({source}, '{self._sql_regex(pattern)}', {group})")

    def extract_metadata(self, df: DataFrame) -> DataFrame:
        out = df.withColumn("raw_content", F.col("content"))
        out = out.withColumn("reference_texts", self._extract_all("raw_content", REF_TAG_PATTERN, 1))
        out = out.withColumn(
            "citation_templates",
            self._extract_all("raw_content", CITE_TEMPLATE_PATTERN, 0),
        )
        out = out.withColumn(
            "citation_markers",
            self._extract_all("raw_content", CITATION_MARKER_PATTERN, 0),
        )
        out = out.withColumn("doi_identifiers", self._extract_all("raw_content", DOI_PATTERN, 0))
        out = out.withColumn("isbn_identifiers", self._extract_all("raw_content", ISBN_PATTERN, 1))
        out = out.withColumn("urls", self._extract_all("raw_content", URL_PATTERN, 0))
        return out

    def clean_text(self, column) -> object:
        text = column
        text = F.regexp_replace(text, r"(?s)<!--.*?-->", " ")
        text = F.regexp_replace(text, REF_TAG_PATTERN, " ")
        text = F.regexp_replace(text, r"<ref[^>]*/>", " ")
        text = F.regexp_replace(text, CITE_TEMPLATE_PATTERN, " ")
        text = F.regexp_replace(text, CITATION_MARKER_PATTERN, "")
        text = F.regexp_replace(text, r"(?s)\{\|.*?\|\}", " ")
        for _ in range(3):
            text = F.regexp_replace(text, r"\{\{[^{}]*\}\}", " ")
        text = F.regexp_replace(text, r"\[\[(?:File|Image|Category):[^\]]*\]\]", " ")
        text = F.regexp_replace(text, r"\[\[[^\]|]*\|([^\]]+)\]\]", "$1")
        text = F.regexp_replace(text, r"\[\[([^\]]+)\]\]", "$1")
        text = F.regexp_replace(text, r"\[https?://[^\s\]]+\s+([^\]]+)\]", "$1")
        text = F.regexp_replace(text, r"\[https?://[^\s\]]+\]", " ")
        text = F.regexp_replace(text, URL_PATTERN, " ")
        text = F.regexp_replace(text, r"(?is)<(script|style)[^>]*>.*?</\1>", " ")
        text = F.regexp_replace(
            text,
            r"(?i)</?(?:b|i|u|em|strong|span|sup|sub|small|big|a|font|abbr|cite)(?:\s[^>]*)?>",
            "",
        )
        text = F.regexp_replace(text, r"</?[A-Za-z][^>]*>", " ")
        for entity, replacement in _ENTITY_MAP.items():
            text = F.regexp_replace(text, entity, replacement)
        text = F.regexp_replace(text, r"&\x23[0-9]{1,6};", " ")
        text = F.regexp_replace(text, r"(?m)^\s*=+\s*(.*?)\s*=+\s*$", "$1")
        text = F.regexp_replace(text, r"'{2,}", "")
        text = F.regexp_replace(text, r"[\u2018\u2019\u201A\u201B]", "'")
        text = F.regexp_replace(text, r"[\u201C\u201D\u201E\u201F]", '"')
        text = F.regexp_replace(text, r"[\u00A0\u2000-\u200A\u202F\u205F\u3000]", " ")
        text = F.regexp_replace(
            text,
            r"[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F\u200B-\u200D\u2060\uFEFF]",
            "",
        )
        text = F.regexp_replace(text, r"[ \t]+", " ")
        text = F.regexp_replace(text, r" +([.,;:!?])", "$1")
        text = F.regexp_replace(text, r" *\n *", "\n")
        text = F.regexp_replace(text, r"\n{3,}", "\n\n")
        return F.trim(text)

    def build_documents(
        self, raw_df: DataFrame, snapshot_id: str, collected_at: str
    ) -> Tuple[DataFrame, Dict[str, object], DataFrame]:
        cfg = self.config
        dedup_window = Window.partitionBy("document_id").orderBy(F.length("content").desc(), F.sha1("content"))
        df = raw_df.withColumn("_rank", F.row_number().over(dedup_window)).filter(F.col("_rank") == 1).drop("_rank")
        df = self.extract_metadata(df)
        df = df.withColumn("clean_content", self.clean_text(F.col("raw_content")))
        df = df.withColumn("raw_chars", F.length("raw_content")).withColumn("clean_chars", F.length("clean_content"))
        df = df.withColumn("content_hash", F.sha1(F.col("clean_content")))
        df = df.withColumn(
            "title",
            F.regexp_replace(F.coalesce(F.col("title"), F.lit("")), r"\s+", " "),
        )
        df = df.withColumn("snapshot_id", F.lit(snapshot_id)).withColumn("collected_at", F.lit(collected_at))
        df = df.withColumn(
            "source_metadata",
            F.to_json(
                F.struct(
                    F.lit(cfg.dataset_name).alias("dataset"),
                    F.lit(cfg.dataset_config).alias("dataset_config"),
                    F.lit("en").alias("language"),
                    F.col("source_link").alias("url"),
                    F.col("title").alias("title"),
                    F.lit(snapshot_id).alias("snapshot_id"),
                )
            ),
        )
        reason = (
            F.when(F.col("clean_chars") == 0, F.lit("empty_after_cleaning"))
            .when(F.col("clean_chars") < cfg.min_chars, F.lit("too_short"))
            .when(
                (F.lit(cfg.max_chars) > 0) & (F.col("clean_chars") > cfg.max_chars),
                F.lit("too_long"),
            )
        )
        df = df.withColumn("exclusion_reason", reason)
        df = df.cache()
        stats = self._collect_stats(df)
        kept = df.filter(F.col("exclusion_reason").isNull()).drop("raw_content", "content", "exclusion_reason")
        return kept, stats, df

    def _collect_stats(self, df: DataFrame) -> Dict[str, object]:
        cfg = self.config
        agg = df.agg(
            F.count("*").alias("total"),
            F.sum(F.when(F.col("exclusion_reason") == "empty_after_cleaning", 1).otherwise(0)).alias("empty"),
            F.sum(F.when(F.col("exclusion_reason") == "too_short", 1).otherwise(0)).alias("too_short"),
            F.sum(F.when(F.col("exclusion_reason") == "too_long", 1).otherwise(0)).alias("too_long"),
            F.sum(F.when(F.col("exclusion_reason").isNull(), 1).otherwise(0)).alias("kept"),
            F.sum(
                F.when(
                    (F.col("clean_chars") >= cfg.survey_min_chars) & (F.col("clean_chars") <= cfg.survey_max_chars),
                    1,
                ).otherwise(0)
            ).alias("in_survey_range"),
            F.sum(F.when(F.col("clean_chars") < cfg.survey_min_chars, 1).otherwise(0)).alias("below_survey_range"),
            F.sum(F.when(F.col("clean_chars") > cfg.survey_max_chars, 1).otherwise(0)).alias("above_survey_range"),
            F.sum(F.when(F.size("urls") > 0, 1).otherwise(0)).alias("docs_with_urls"),
            F.sum(
                F.when(
                    F.size("reference_texts") + F.size("citation_templates") + F.size("citation_markers") > 0,
                    1,
                ).otherwise(0)
            ).alias("docs_with_citations"),
            F.avg("clean_chars").alias("mean_chars"),
            F.expr("percentile_approx(clean_chars, array(0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0), 1000)").alias(
                "quantiles"
            ),
        ).first()
        total = int(agg["total"] or 0)

        def pct(value: Optional[int]) -> Optional[float]:
            return (100.0 * int(value or 0) / total) if total else None

        quantile_names = ["min", "p05", "p25", "median", "p75", "p95", "max"]
        quantiles = dict(zip(quantile_names, agg["quantiles"] or []))
        return {
            "documents_after_id_dedup": total,
            "excluded_empty_after_cleaning": {
                "count": int(agg["empty"] or 0),
                "percent": pct(agg["empty"]),
            },
            "excluded_too_short": {
                "count": int(agg["too_short"] or 0),
                "percent": pct(agg["too_short"]),
                "min_chars": cfg.min_chars,
            },
            "excluded_too_long": {
                "count": int(agg["too_long"] or 0),
                "percent": pct(agg["too_long"]),
                "max_chars": cfg.max_chars,
            },
            "kept": {"count": int(agg["kept"] or 0), "percent": pct(agg["kept"])},
            "length_distribution_chars": {"mean": agg["mean_chars"], **quantiles},
            "survey_range_chars": [cfg.survey_min_chars, cfg.survey_max_chars],
            "in_survey_range": {
                "count": int(agg["in_survey_range"] or 0),
                "percent": pct(agg["in_survey_range"]),
            },
            "below_survey_range": {
                "count": int(agg["below_survey_range"] or 0),
                "percent": pct(agg["below_survey_range"]),
            },
            "above_survey_range": {
                "count": int(agg["above_survey_range"] or 0),
                "percent": pct(agg["above_survey_range"]),
            },
            "documents_with_urls": {
                "count": int(agg["docs_with_urls"] or 0),
                "percent": pct(agg["docs_with_urls"]),
            },
            "documents_with_citations": {
                "count": int(agg["docs_with_citations"] or 0),
                "percent": pct(agg["docs_with_citations"]),
            },
        }
