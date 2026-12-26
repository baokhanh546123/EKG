"""Relation extraction over candidate sentences and linking to mentions."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import pandas as pd
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from eskg.model.config import Config
from eskg.model.schemas import RELATION_PREDICTION_SCHEMA
from eskg.tasks.refinement.confidence import ner_confidence_ok
from eskg.tasks.relation.dependency import extract_dependency_triples
from eskg.tasks.relation.patterns import extract_pattern_triples
from eskg.tasks.relation.rebel import parse_rebel_tokens, plan_token_batches
from eskg.utils.log import LOGGER
from eskg.utils.text import key_udf


class RelationExtractor:
    def __init__(self, config: Config):
        self.config = config

    def dependencies_available(self, backend: Optional[str] = None) -> Tuple[bool, str]:
        backend = backend or self.config.relation_backend
        if backend == "none":
            return False, "relation_backend is 'none'"
        if backend in {"auto", "rebel"}:
            missing = []
            for module in ("torch", "transformers"):
                try:
                    __import__(module)
                except ImportError:
                    missing.append(module)
            if missing:
                return False, "missing dependencies: " + ", ".join(missing)
            return True, "ok"
        if backend in {"dep", "pattern"}:
            return True, "ok"
        return False, f"unknown backend: {backend}"

    def candidate_sentences(self, sentences: DataFrame, mentions: DataFrame) -> DataFrame:
        cfg = self.config
        valid_mentions = mentions

        # 1. Filter mentions based on NER confidence threshold
        if cfg.drop_mentions_below_threshold:
            valid_mentions = valid_mentions.filter(ner_confidence_ok(cfg))

        # 2. Keep only sentences with at least 2 distinct entity keys
        per_sentence = (
            valid_mentions.groupBy("document_id", "sentence_id")
            .agg(F.countDistinct("entity_key").alias("distinct_entities"))
            .filter(F.col("distinct_entities") >= 2)
        )

        # 3. Join with sentences and filter out short or extremely long sentences
        candidates = (
            sentences.join(per_sentence, ["document_id", "sentence_id"], "inner")
            .withColumn("_sent_len", F.length(F.trim(F.col("text"))))
            .filter(F.col("_sent_len") >= cfg.relation_min_sentence_chars)
            .filter(
                (F.lit(cfg.relation_max_sentence_chars) <= 0) | (F.col("_sent_len") <= cfg.relation_max_sentence_chars)
            )
            .select("document_id", "sentence_id", "text")
        )

        if cfg.relation_max_sentences > 0:
            candidates = candidates.orderBy(
                F.sha1(F.concat_ws("|", "document_id", F.col("sentence_id").cast("string")))
            ).limit(cfg.relation_max_sentences)

        return candidates

    def predict(
        self,
        candidates: DataFrame,
        total_candidates: Optional[int] = None,
        checkpoint_dir: Optional[str] = None,
    ) -> DataFrame:

        ok, reason = self.dependencies_available()
        if not ok:
            raise RuntimeError(reason)

        cfg = self.config
        model_name = cfg.relation_model
        requested_device = cfg.relation_device
        requested_precision = getattr(cfg, "relation_precision", "auto").lower()

        max_batch = max(1, int(cfg.relation_batch_size))
        num_beams = max(1, int(cfg.relation_num_beams))
        max_input_tokens = int(cfg.relation_max_input_tokens)
        max_new_tokens = int(cfg.relation_max_new_tokens)
        token_budget = max(1, int(cfg.relation_token_budget))
        num_partitions = max(1, int(getattr(cfg, "relation_partitions", 1)))

        if requested_precision not in {"auto", "fp16", "float16", "fp32", "float32"}:
            raise ValueError(f"Unsupported relation_precision: {requested_precision}")

        if max_input_tokens <= 0 or max_new_tokens <= 0:
            raise ValueError("relation_max_input_tokens and relation_max_new_tokens must be positive")

        LOGGER.info(
            "RelationExtractor: Starting Spark-native REBEL inference (candidates=%s, partitions=%d, batch_size=%d, token_budget=%d, beams=%d)",
            total_candidates,
            num_partitions,
            max_batch,
            token_budget,
            num_beams,
        )

        input_df = candidates.select(
            F.col("document_id").cast("string").alias("document_id"),
            F.col("sentence_id").cast("int").alias("sentence_id"),
            F.col("text").cast("string").alias("text"),
        ).filter(
            F.col("document_id").isNotNull()
            & F.col("sentence_id").isNotNull()
            & F.col("text").isNotNull()
            & (F.length(F.trim(F.col("text"))) > 0)
        )

        current_partitions = input_df.rdd.getNumPartitions()

        if current_partitions > num_partitions:
            input_df = input_df.coalesce(num_partitions)
        elif current_partitions < num_partitions:
            input_df = input_df.repartition(num_partitions)

        LOGGER.info(
            "RelationExtractor: Input partitions=%d, target partitions=%d",
            current_partitions,
            num_partitions,
        )

        def partition_predict(iterator):
            import gc
            import time

            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            device = requested_device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("relation_device='cuda' but CUDA is unavailable on this Spark executor")

            if requested_precision == "auto":
                use_fp16 = device == "cuda"
            elif requested_precision in {"fp16", "float16"}:
                use_fp16 = device == "cuda"
            else:
                use_fp16 = False

            torch_dtype = torch.float16 if use_fp16 else torch.float32
            tokenizer = None
            model = None

            def load_model():
                nonlocal tokenizer, model
                if model is not None:
                    return
                LOGGER.info(
                    "RelationExtractor Executor: Loading model='%s', device=%s, precision=%s",
                    model_name,
                    device,
                    "float16" if use_fp16 else "float32",
                )
                start_time = time.perf_counter()
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                try:
                    model = AutoModelForSeq2SeqLM.from_pretrained(
                        model_name, torch_dtype=torch_dtype, attn_implementation="sdpa"
                    )
                except Exception:
                    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, torch_dtype=torch_dtype)
                model = model.to(device).eval()
                LOGGER.info(
                    "RelationExtractor Executor: Model loaded in %.1fs",
                    time.perf_counter() - start_time,
                )

            def process_batch(records):
                if not records:
                    return []
                if cfg.relation_dedup_sentences:
                    index_by_text = {}
                    unique_texts = []
                    occurrences = []
                    for position, record in enumerate(records):
                        text = record["text"]
                        slot = index_by_text.get(text)
                        if slot is None:
                            slot = len(unique_texts)
                            index_by_text[text] = slot
                            unique_texts.append(text)
                            occurrences.append([])
                        occurrences[slot].append(position)
                else:
                    unique_texts = [record["text"] for record in records]
                    occurrences = [[position] for position in range(len(records))]

                load_model()
                encoded = tokenizer(
                    unique_texts,
                    max_length=max_input_tokens,
                    truncation=True,
                    padding=False,
                )["input_ids"]
                order = sorted(range(len(encoded)), key=lambda i: -len(encoded[i]))
                batches = [
                    [order[k] for k in range(start, end)]
                    for start, end in plan_token_batches([len(encoded[i]) for i in order], token_budget, max_batch)
                ]

                def generate_batch(
                    batch: List[int],
                ) -> List[Tuple[int, List[Dict[str, object]]]]:
                    try:
                        batch_inputs = tokenizer.pad(
                            {"input_ids": [encoded[i] for i in batch]},
                            padding=True,
                            return_tensors="pt",
                        ).to(device)

                        with torch.inference_mode():
                            outputs = model.generate(
                                batch_inputs["input_ids"],
                                attention_mask=batch_inputs["attention_mask"],
                                max_new_tokens=max_new_tokens,
                                num_beams=num_beams,
                                num_return_sequences=1,
                                do_sample=False,
                                length_penalty=0,
                                output_scores=True,
                                return_dict_in_generate=True,
                            )

                            sequences = outputs.sequences
                            transition_scores = model.compute_transition_scores(
                                sequences,
                                outputs.scores,
                                beam_indices=getattr(outputs, "beam_indices", None),
                                normalize_logits=True,
                            )

                        generated = sequences[:, 1:].tolist()
                        score_matrix = transition_scores.float().cpu().tolist()

                    except RuntimeError as exc:
                        if "out of memory" not in str(exc).lower() or len(batch) == 1:
                            raise

                        if device == "cuda":
                            torch.cuda.empty_cache()

                        middle = len(batch) // 2
                        LOGGER.warning(
                            "RelationExtractor: CUDA OOM at batch of %d sentences, splitting",
                            len(batch),
                        )
                        return generate_batch(batch[:middle]) + generate_batch(batch[middle:])

                    results = []
                    for row, index in enumerate(batch):
                        tokens = tokenizer.convert_ids_to_tokens(generated[row])
                        logprobs = score_matrix[row] if row < len(score_matrix) else []

                        if len(logprobs) < len(tokens):
                            logprobs.extend([float("nan")] * (len(tokens) - len(logprobs)))
                        elif len(logprobs) > len(tokens):
                            logprobs = logprobs[: len(tokens)]

                        triples = parse_rebel_tokens(
                            tokens,
                            logprobs,
                            tokenizer.convert_tokens_to_string,
                        )
                        results.append((index, triples))
                    return results

                output_rows = []
                total_sub_batches = len(batches)
                for sub_idx, batch_indices in enumerate(batches, start=1):
                    LOGGER.info(
                        "RelationExtractor Executor: Sub-batch processing [%d/%d] (%d items)",
                        sub_idx,
                        total_sub_batches,
                        len(batch_indices),
                    )
                    for index, triples in generate_batch(batch_indices):
                        for position in occurrences[index]:
                            record = records[position]
                            for triple in triples:
                                probability = triple.get("probability", float("nan"))
                                output_rows.append(
                                    (
                                        str(record["document_id"]),
                                        int(record["sentence_id"]),
                                        str(triple["head"]),
                                        str(triple["type"]),
                                        str(triple["tail"]),
                                        float(probability),
                                    )
                                )
                return output_rows

            records = []
            processed_sentences = 0
            last_report_time = time.perf_counter()
            try:
                for row in iterator:
                    records.append(
                        {
                            "document_id": row["document_id"],
                            "sentence_id": row["sentence_id"],
                            "text": row["text"],
                        }
                    )
                    if len(records) >= max_batch:
                        output_rows = process_batch(records)
                        for output_row in output_rows:
                            yield output_row
                        processed_sentences += len(records)
                        records.clear()

                        now = time.perf_counter()
                        if now - last_report_time > 15.0:
                            LOGGER.info(
                                "RelationExtractor Executor Progress: Sentences generated so far: %d",
                                processed_sentences,
                            )
                            last_report_time = now
                if records:
                    output_rows = process_batch(records)
                    for output_row in output_rows:
                        yield output_row
                    processed_sentences += len(records)
                    records.clear()
                LOGGER.info(
                    "RelationExtractor Executor: Finished partition (processed_sentences=%d)",
                    processed_sentences,
                )
            finally:
                if model is not None:
                    del model
                if tokenizer is not None:
                    del tokenizer
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()

        prediction_rdd = input_df.rdd.mapPartitions(partition_predict)
        predictions = candidates.sparkSession.createDataFrame(prediction_rdd, schema=RELATION_PREDICTION_SCHEMA)
        LOGGER.info("RelationExtractor: Spark-native prediction DataFrame created")
        return predictions

    @staticmethod
    def link_to_mentions(
        predictions: DataFrame,
        mentions: DataFrame,
        sentences: DataFrame,
        min_overlap: float = 0.5,
        method: str = "sentence_level_seq2seq",
    ) -> DataFrame:
        LOGGER.info("RelationExtractor: Linking predicted relations back to extracted entity mentions...")
        ment = mentions.select(
            "document_id",
            "sentence_id",
            "mention_id",
            "text",
            "begin",
            "end",
            "label",
            "entity_key",
            "entity_id",
            "coarse_type",
            "fine_type",
            "confidence",
        )
        unique = predictions.groupBy("document_id", "sentence_id", "head", "relation", "tail").agg(
            F.max("sequence_probability").alias("sequence_probability")
        )
        preds = unique.withColumn("head_key", key_udf(F.col("head"))).withColumn("tail_key", key_udf(F.col("tail")))
        preds = preds.withColumn("predicate", F.lower(F.trim(F.regexp_replace("relation", r"\s+", " "))))
        preds = preds.withColumn(
            "triple_row_id",
            F.sha1(
                F.concat_ws(
                    "|",
                    "document_id",
                    F.col("sentence_id").cast("string"),
                    "head",
                    "predicate",
                    "tail",
                )
            ),
        )

        def mention_candidates(role: str, key_column: str) -> DataFrame:
            joined = preds.alias("p").join(
                ment.alias("m"),
                on=[
                    F.col("p.document_id") == F.col("m.document_id"),
                    F.col("p.sentence_id") == F.col("m.sentence_id"),
                ],
                how="inner",
            )
            p_tokens = F.split(F.col(f"p.{key_column}"), " ")
            m_tokens = F.split(F.col("m.entity_key"), " ")
            intersection = F.size(F.array_intersect(p_tokens, m_tokens)).cast("double")
            union = F.size(F.array_union(p_tokens, m_tokens)).cast("double")
            p_token_count = F.size(p_tokens).cast("double")
            m_token_count = F.size(m_tokens).cast("double")
            exact = F.col(f"p.{key_column}") == F.col("m.entity_key")
            # containment 2 chiều: "obama" ⊂ "barack obama", "university of california" ⊃ "california"
            pred_in_mention = F.expr(
                f"array_except(split(p.{key_column}, ' '), split(m.entity_key, ' ')) = array()"
            ) & (p_token_count > 0)
            mention_in_pred = F.expr(
                f"array_except(split(m.entity_key, ' '), split(p.{key_column}, ' ')) = array()"
            ) & (m_token_count > 0)
            scored = (
                joined.withColumn("_exact", exact.cast("int"))
                .withColumn(
                    "_coverage",
                    F.when(p_token_count > 0, intersection / p_token_count).otherwise(F.lit(0.0)),
                )
                .withColumn(
                    "_jaccard",
                    F.when(union > 0, intersection / union).otherwise(F.lit(0.0)),
                )
                .withColumn("_contain", (pred_in_mention | mention_in_pred).cast("int"))
                .filter(
                    (F.col("_jaccard") >= min_overlap)
                    | (F.col("_exact") == 1)
                    | (F.col("_contain") == 1)
                    | (F.col("_coverage") >= 0.67)  # token coverage cao
                )
            )
            return scored.select(
                F.col("p.triple_row_id").alias("triple_row_id"),
                F.col("m.mention_id").alias(f"{role}_mention_id"),
                F.col("m.text").alias(f"{role}_text"),
                F.col("m.begin").alias(f"{role}_begin"),
                F.col("m.end").alias(f"{role}_end"),
                F.col("m.label").alias(f"{role}_label"),
                F.col("m.entity_key").alias(f"{role}_key"),
                F.col("m.entity_id").alias(f"{role}_entity_id"),
                F.col("m.coarse_type").alias(f"{role}_type"),
                F.col("m.fine_type").alias(f"{role}_fine_type"),
                F.col("m.confidence").alias(f"{role}_ner_confidence"),
                F.col("_exact").alias(f"{role}_exact"),
                F.col("_coverage").alias(f"{role}_coverage"),
                F.col("_contain").alias(f"{role}_contain"),
                F.col("_jaccard").alias(f"{role}_match_score"),
            )

        head_candidates = mention_candidates("subject", "head_key").alias("h")
        tail_candidates = mention_candidates("object", "tail_key").alias("t")

        pairs = (
            head_candidates.join(tail_candidates, "triple_row_id", "inner")
            .filter(F.col("subject_mention_id") != F.col("object_mention_id"))
            .filter(F.col("subject_entity_id") != F.col("object_entity_id"))
            .withColumn("_exact_total", F.col("subject_exact") + F.col("object_exact"))
            .withColumn("_coverage_total", F.col("subject_coverage") + F.col("object_coverage"))
            .withColumn("_contain_total", F.col("subject_contain") + F.col("object_contain"))
            .withColumn(
                "_jaccard_total",
                F.col("subject_match_score") + F.col("object_match_score"),
            )
            .withColumn(
                "_span_gap",
                F.greatest(
                    F.lit(0),
                    F.greatest(F.col("subject_begin"), F.col("object_begin"))
                    - F.least(F.col("subject_end"), F.col("object_end"))
                    - F.lit(1),
                ),
            )
            .withColumn(
                "_confidence_total",
                F.coalesce(F.col("subject_ner_confidence"), F.lit(0.0))
                + F.coalesce(F.col("object_ner_confidence"), F.lit(0.0)),
            )
        )
        pair_window = Window.partitionBy("triple_row_id").orderBy(
            F.col("_exact_total").desc(),
            F.col("_coverage_total").desc(),
            F.col("_jaccard_total").desc(),
            F.col("_span_gap").asc(),
            F.col("_confidence_total").desc(),
            F.col("subject_begin").asc(),
            F.col("object_begin").asc(),
            F.col("subject_mention_id").asc(),
            F.col("object_mention_id").asc(),
        )
        best_pairs = pairs.withColumn("_pair_rank", F.row_number().over(pair_window)).filter(F.col("_pair_rank") == 1)

        linked = preds.join(best_pairs, "triple_row_id", "inner")
        linked = linked.join(
            sentences.select("document_id", "sentence_id", F.col("text").alias("sentence_text")),
            ["document_id", "sentence_id"],
            "left",
        )
        output_df = linked.select(
            F.sha1(
                F.concat_ws(
                    "|",
                    "document_id",
                    F.col("sentence_id").cast("string"),
                    "subject_mention_id",
                    "predicate",
                    "object_mention_id",
                )
            ).alias("raw_triple_id"),
            "document_id",
            "sentence_id",
            "sentence_text",
            "subject_mention_id",
            "subject_text",
            "subject_begin",
            "subject_end",
            "subject_label",
            "subject_key",
            "subject_entity_id",
            "subject_type",
            "subject_fine_type",
            "subject_ner_confidence",
            "subject_match_score",
            "predicate",
            "object_mention_id",
            "object_text",
            "object_begin",
            "object_end",
            "object_label",
            "object_key",
            "object_entity_id",
            "object_type",
            "object_fine_type",
            "object_ner_confidence",
            "object_match_score",
            "sequence_probability",
            F.lit(method).alias("extraction_method"),
        ).dropDuplicates(["raw_triple_id"])
        LOGGER.info("RelationExtractor: Mention linking and validation graph successfully initialized.")
        return output_df

    def predict_dependency(
        self,
        candidates: DataFrame,
        mentions: DataFrame,
        tokens: DataFrame,
    ) -> DataFrame:
        cfg = self.config
        LOGGER.info("RelationExtractor: Starting Shortest Dependency Path (SDP) extraction...")

        valid_mentions = mentions
        if cfg.drop_mentions_below_threshold:
            valid_mentions = valid_mentions.filter(ner_confidence_ok(cfg))

        per_sent_mentions = valid_mentions.groupBy("document_id", "sentence_id").agg(
            F.collect_list(F.struct("text", "coarse_type", "confidence", "token_indices")).alias("mentions")
        )
        per_sent_tokens = tokens.groupBy("document_id", "sentence_id").agg(
            F.collect_list(F.struct("token_idx", "text", "pos", "head")).alias("tokens")
        )

        joined = (
            candidates.select("document_id", "sentence_id")
            .join(per_sent_mentions, ["document_id", "sentence_id"], "inner")
            .join(per_sent_tokens, ["document_id", "sentence_id"], "inner")
        )

        max_path_len = int(getattr(cfg, "relation_dep_max_path", 6))
        columns = [field.name for field in RELATION_PREDICTION_SCHEMA.fields]

        def run(iterator):
            import time

            processed_count = 0
            last_report = time.perf_counter()
            for pdf in iterator:
                rows = []
                for doc_id, sent_id, m_list, t_list in zip(
                    pdf["document_id"],
                    pdf["sentence_id"],
                    pdf["mentions"],
                    pdf["tokens"],
                ):
                    for head, predicate, tail, prob in extract_dependency_triples(
                        t_list, m_list, max_path_len=max_path_len
                    ):
                        rows.append((doc_id, int(sent_id), head, predicate, tail, float(prob)))
                    processed_count += 1
                    now = time.perf_counter()
                    if now - last_report > 15.0:
                        LOGGER.info(
                            "Dependency RelationExtractor: Processed %d candidate sentences...",
                            processed_count,
                        )
                        last_report = now
                yield pd.DataFrame(rows, columns=columns)

        return joined.mapInPandas(run, RELATION_PREDICTION_SCHEMA)

    def predict_pattern(self, candidates: DataFrame, mentions: DataFrame) -> DataFrame:
        cfg = self.config
        LOGGER.info("RelationExtractor: Starting pattern-based relation extraction predict process...")
        valid = mentions
        if cfg.drop_mentions_below_threshold:
            valid = valid.filter(ner_confidence_ok(cfg))
        per_sentence = valid.groupBy("document_id", "sentence_id").agg(
            F.collect_list(F.struct("text", "coarse_type", "confidence")).alias("mentions")
        )
        joined = candidates.join(per_sentence, ["document_id", "sentence_id"], "inner").select(
            "document_id", "sentence_id", "text", "mentions"
        )
        max_gap = int(cfg.relation_pattern_max_gap)
        columns = [field.name for field in RELATION_PREDICTION_SCHEMA.fields]

        def run(iterator):
            import time

            processed_count = 0
            last_report_time = time.perf_counter()
            for pdf in iterator:
                rows = []
                for document_id, sentence_id, text, items in zip(
                    pdf["document_id"], pdf["sentence_id"], pdf["text"], pdf["mentions"]
                ):
                    for head, predicate, tail, probability in extract_pattern_triples(text, items, max_gap):
                        rows.append(
                            (
                                document_id,
                                int(sentence_id),
                                head,
                                predicate,
                                tail,
                                float(probability),
                            )
                        )
                    processed_count += 1

                    now = time.perf_counter()
                    if now - last_report_time > 15.0:
                        LOGGER.info(
                            "Pattern RelationExtractor Executor: Processed %d candidate sentences...",
                            processed_count,
                        )
                        last_report_time = now
                yield pd.DataFrame(rows, columns=columns)
            LOGGER.info(
                "Pattern RelationExtractor Executor: Completed partition. Processed %d sentences.",
                processed_count,
            )

        return joined.mapInPandas(run, RELATION_PREDICTION_SCHEMA)
