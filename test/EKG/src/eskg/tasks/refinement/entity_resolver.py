"""Entity resolution by coreference, alias, string and semantic similarity."""

from __future__ import annotations

import re
import sys
import time
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T
from tqdm.auto import tqdm

from eskg.model.config import Config
from eskg.model.status import StageStatus
from eskg.utils.log import LOGGER


class UnionFind:
    def __init__(self, items: Iterable[str]):
        self.parent = {i: i for i in items}
        self.size = {i: 1 for i in self.parent}

    def find(self, item: str) -> str:
        parent = self.parent
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(self, a: str, b: str, max_size: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.size[ra] + self.size[rb] > max_size:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return True


ROMAN_TOKEN = re.compile(r"^(?=[ivxlcdm]+$)m{0,4}(cm|cd|d?c{0,3})(xc|xl|l?x{0,3})(ix|iv|v?i{0,3})$")


def numeric_signature(key: str) -> Tuple[str, ...]:
    return tuple(sorted(t for t in key.split() if t.isdigit() or ROMAN_TOKEN.match(t)))


def similarity_ratio(a: str, b: str) -> float:
    import difflib

    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    if matcher.real_quick_ratio() < 0.5 or matcher.quick_ratio() < 0.5:
        return 0.0
    return matcher.ratio()


class EntityResolver:
    def __init__(self, spark: SparkSession, config: Config):
        self.spark = spark
        self.config = config
        self.merge_log: List[Tuple[str, str, str, float]] = []
        self.stats: Dict[str, object] = {}

    def _merge(self, uf: UnionFind, a: str, b: str, method: str, score: float) -> bool:
        if uf.union(a, b, self.config.max_cluster_size):
            self.merge_log.append((a, b, method, float(score)))
            return True
        self.stats["merges_rejected_by_cluster_size"] = int(self.stats.get("merges_rejected_by_cluster_size", 0)) + 1
        return False

    def _shared_document_pairs(self, pairs: List[Tuple[str, str]], mentions: DataFrame) -> set:
        if not pairs:
            return set()
        schema = T.StructType(
            [
                T.StructField("a_id", T.StringType()),
                T.StructField("b_id", T.StringType()),
            ]
        )
        pair_df = self.spark.createDataFrame(pairs, schema)
        docs = mentions.select("entity_id", "document_id").distinct()
        shared = (
            pair_df.join(
                docs.withColumnRenamed("entity_id", "a_id").withColumnRenamed("document_id", "a_doc"),
                "a_id",
            )
            .join(
                docs.withColumnRenamed("entity_id", "b_id").withColumnRenamed("document_id", "b_doc"),
                "b_id",
            )
            .filter(F.col("a_doc") == F.col("b_doc"))
            .select("a_id", "b_id")
            .distinct()
        )
        return {(r["a_id"], r["b_id"]) for r in shared.collect()}

    def _coreference_step(self, uf: UnionFind, coref_pairs: List[Tuple[str, str]]) -> None:
        LOGGER.info("EntityResolver: Applying coreference resolution clusters...")
        merged = 0
        for a, b in coref_pairs:
            if a in uf.parent and b in uf.parent and self._merge(uf, a, b, "coreference_cluster", 1.0):
                merged += 1
        self.stats["coreference_merges"] = merged
        LOGGER.info("EntityResolver: Coreference stage merged %d nodes", merged)

    def _alias_containment_step(self, uf: UnionFind, entities: pd.DataFrame, mentions: DataFrame) -> None:
        LOGGER.info("EntityResolver: Beginning alias containment heuristics...")
        persons = entities[entities["coarse_type"] == "PER"]
        long_by_last: Dict[str, List[str]] = {}
        for entity_id, key in zip(persons["entity_id"], persons["entity_key"]):
            tokens = key.split()
            if len(tokens) >= 2:
                long_by_last.setdefault(tokens[-1], []).append(entity_id)
        candidates: List[Tuple[str, str]] = []
        for entity_id, key in zip(persons["entity_id"], persons["entity_key"]):
            tokens = key.split()
            if len(tokens) == 1 and len(key) >= 3:
                longs = long_by_last.get(key, [])
                if len(longs) == 1:
                    candidates.append((entity_id, longs[0]))
        LOGGER.info(
            "EntityResolver: Found %d same-last-name candidate pairs; validating document co-occurrence...",
            len(candidates),
        )
        accepted = self._shared_document_pairs(candidates, mentions)
        merged = 0
        for a, b in sorted(accepted):
            if self._merge(uf, a, b, "alias_containment_same_document", 1.0):
                merged += 1
        self.stats["alias_containment_candidates"] = len(candidates)
        self.stats["alias_containment_merges"] = merged
        LOGGER.info("EntityResolver: Alias containment stage merged %d nodes", merged)

    def _string_similarity_step(self, uf: UnionFind, entities: pd.DataFrame) -> None:
        LOGGER.info("EntityResolver: Executing string similarity resolution...")
        threshold = self.config.string_similarity_threshold
        skipped_blocks = 0
        comparisons = 0
        merged = 0
        groups = list(entities.groupby("coarse_type"))
        pbar = tqdm(
            groups,
            desc="  └─ String Similarity",
            unit="type",
            file=sys.stdout,
            dynamic_ncols=True,
        )
        for coarse_type, group in pbar:
            pbar.set_postfix(type=coarse_type, merged=merged, refresh=False)
            ids = group["entity_id"].tolist()
            keys = group["entity_key"].tolist()
            blocks: Dict[Tuple[str, str], List[int]] = {}
            for index, key in enumerate(keys):
                tokens = key.split()
                if not tokens:
                    continue
                blocks.setdefault(("prefix", key[:4]), []).append(index)
                blocks.setdefault(("last", tokens[-1]), []).append(index)
            seen_pairs: set = set()
            for members in blocks.values():
                if len(members) < 2:
                    continue
                if len(members) > self.config.max_block_size:
                    skipped_blocks += 1
                    continue
                for position, i in enumerate(members):
                    for j in members[position + 1 :]:
                        pair = (i, j) if i < j else (j, i)
                        if pair in seen_pairs:
                            continue
                        seen_pairs.add(pair)
                        a, b = keys[pair[0]], keys[pair[1]]
                        if min(len(a), len(b)) < 5 or abs(len(a) - len(b)) > 0.2 * max(len(a), len(b)):
                            continue
                        if numeric_signature(a) != numeric_signature(b):
                            continue
                        comparisons += 1
                        score = similarity_ratio(a, b)
                        if score >= threshold and self._merge(
                            uf, ids[pair[0]], ids[pair[1]], "string_similarity", score
                        ):
                            merged += 1
        pbar.close()
        self.stats["string_similarity_comparisons"] = comparisons
        self.stats["string_similarity_skipped_blocks"] = skipped_blocks
        self.stats["string_similarity_merges"] = merged
        LOGGER.info(
            "EntityResolver: String similarity step made %d comparisons and merged %d nodes (skipped %d blocks)",
            comparisons,
            merged,
            skipped_blocks,
        )

    def _semantic_step(self, uf: UnionFind, entities: pd.DataFrame) -> None:
        cfg = self.config
        LOGGER.info(
            "EntityResolver: Running semantic matching using model: %s",
            cfg.embedding_model,
        )
        merged = 0
        candidate_pairs = 0
        try:
            import torch
            from sentence_transformers import SentenceTransformer, util

            device = cfg.embedding_device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA device is not available")

            model = SentenceTransformer(cfg.embedding_model, device=device)
            # Thực thể + ngữ cảnh ngắn chỉ cần tối đa 64 tokens -> tăng tốc ~3x trên CPU
            model.max_seq_length = 64
            if device == "cuda":
                model.half()  # Dùng FP16 trên GPU để tăng tốc gấp đôi

            batch_size = max(int(cfg.embedding_batch_size), 128 if device == "cuda" else 64)

            for coarse_type, group in entities.groupby("coarse_type"):
                if len(group) < 2:
                    continue
                group = group.reset_index(drop=True)

                # Cắt ngắn chuỗi đầu vào để giảm thời gian tokenize & padding
                texts = [
                    f"{surface} ({fine}): {(context or '')[:100]}"
                    for surface, fine, context in zip(group["canonical_surface"], group["fine_type"], group["context"])
                ]

                LOGGER.info(
                    "EntityResolver [%s]: Encoding %d entities on %s...",
                    coarse_type,
                    len(texts),
                    device,
                )
                with torch.inference_mode():
                    embeddings = model.encode(
                        texts,
                        batch_size=batch_size,
                        convert_to_tensor=True,
                        normalize_embeddings=True,
                        show_progress_bar=True,
                    )

                ids = group["entity_id"].tolist()
                keys = group["entity_key"].tolist()
                num_sigs = [numeric_signature(k) for k in keys]
                n = len(ids)
                k = min(int(cfg.semantic_top_k) + 1, n)  # +1 vì kết quả đầu tiên là chính nó

                # Dùng semantic_search tối ưu sẵn thay vì nhân ma trận lớn & argpartition thủ công
                hits_list = util.semantic_search(
                    embeddings,
                    embeddings,
                    query_chunk_size=1024,
                    corpus_chunk_size=10000,
                    top_k=k,
                    score_function=util.dot_score,
                )

                emb_np = embeddings.cpu().numpy()
                cluster_members: Dict[str, set] = {}
                for idx, entity_id in enumerate(ids):
                    root = uf.find(entity_id)
                    cluster_members.setdefault(root, set()).add(idx)

                seen_pairs = set()
                threshold = cfg.semantic_similarity_threshold

                for i, hits in enumerate(hits_list):
                    for hit in hits:
                        j = int(hit["corpus_id"])
                        score = float(hit["score"])
                        if i == j or score < threshold:
                            continue

                        pair = (min(i, j), max(i, j))
                        if pair in seen_pairs:
                            continue
                        seen_pairs.add(pair)

                        if num_sigs[i] != num_sigs[j]:
                            continue

                        root_i = uf.find(ids[i])
                        root_j = uf.find(ids[j])
                        if root_i == root_j:
                            continue

                        members_i = cluster_members.get(root_i, {i})
                        members_j = cluster_members.get(root_j, {j})

                        # Kiểm tra complete-linkage nhanh trên numpy
                        sim_matrix = emb_np[list(members_i)] @ emb_np[list(members_j)].T
                        min_cluster_similarity = float(np.min(sim_matrix))

                        if min_cluster_similarity < threshold:
                            continue

                        candidate_pairs += 1
                        if self._merge(
                            uf,
                            ids[i],
                            ids[j],
                            "semantic_embedding",
                            min_cluster_similarity,
                        ):
                            merged += 1
                            new_root = uf.find(ids[i])
                            cluster_members[new_root] = members_i | members_j
                            if root_i != new_root:
                                cluster_members.pop(root_i, None)
                            if root_j != new_root:
                                cluster_members.pop(root_j, None)

            self.stats["semantic_status"] = StageStatus.IMPLEMENTED
            self.stats["semantic_candidate_pairs"] = candidate_pairs
            self.stats["semantic_merges"] = merged
            LOGGER.info(
                "EntityResolver: Semantic embedding step found %d matching candidate pairs, merged %d nodes",
                candidate_pairs,
                merged,
            )
        except Exception as exc:
            LOGGER.warning("EntityResolver: Semantic entity matching unavailable: %s", exc)
            self.stats["semantic_status"] = StageStatus.UNAVAILABLE
            self.stats["semantic_reason"] = str(exc)

    def resolve(
        self,
        entities: pd.DataFrame,
        mentions: DataFrame,
        coref_pairs: List[Tuple[str, str]],
        preferred_canonicals: Optional[set] = None,
    ) -> pd.DataFrame:
        LOGGER.info(
            "EntityResolver: Initializing resolving workflow with %d unique entities...",
            len(entities),
        )
        t_start = time.perf_counter()
        uf = UnionFind(entities["entity_id"].tolist())
        self.stats["entities_before_resolution"] = int(len(entities))
        if coref_pairs:
            self._coreference_step(uf, coref_pairs)
        else:
            self.stats["coreference_merges"] = 0
        if self.config.enable_alias_containment:
            self._alias_containment_step(uf, entities, mentions)
        if self.config.enable_string_resolution:
            self._string_similarity_step(uf, entities)
        if self.config.enable_semantic_resolution:
            self._semantic_step(uf, entities)
        else:
            self.stats["semantic_status"] = StageStatus.SKIPPED

        LOGGER.info("EntityResolver: Extracting resolution roots and calculating canonical representatives...")
        roots = {entity_id: uf.find(entity_id) for entity_id in entities["entity_id"]}
        frame = entities.assign(root=entities["entity_id"].map(roots))
        ordered = frame.sort_values(["root", "frequency", "canonical_surface"], ascending=[True, False, True])
        canonical_by_root: Dict[str, str] = {}
        preferred = preferred_canonicals or set()
        for root, group in ordered.groupby("root", sort=False):
            pool = group[group["entity_id"].isin(preferred)] if preferred else group.iloc[0:0]
            if len(pool) == 0:
                pool = group
            best = pool.assign(_len=pool["canonical_surface"].str.len()).sort_values(
                ["frequency", "_len", "entity_id"], ascending=[False, False, True]
            )
            canonical_by_root[root] = best.iloc[0]["entity_id"]
        methods: Dict[str, set] = {}
        best_score: Dict[str, float] = {}
        for a, b, method, score in self.merge_log:
            for node in (a, b):
                methods.setdefault(node, set()).add(method)
                best_score[node] = max(best_score.get(node, 0.0), score)
        records = []
        for entity_id, root in roots.items():
            canonical_id = canonical_by_root[root]
            if entity_id == canonical_id and entity_id not in methods:
                method_list = ["identity"]
            else:
                method_list = sorted(methods.get(entity_id, {"identity"}))
            records.append(
                {
                    "entity_id": entity_id,
                    "canonical_id": canonical_id,
                    "resolution_methods": method_list,
                    "resolution_score": best_score.get(entity_id),
                }
            )
        mapping = pd.DataFrame.from_records(records)
        self.stats["entities_after_resolution"] = int(mapping["canonical_id"].nunique())
        self.stats["entities_merged"] = int((mapping["entity_id"] != mapping["canonical_id"]).sum())
        self.stats["merge_log_size"] = len(self.merge_log)
        LOGGER.info(
            "EntityResolver: Finished resolution in %.4f seconds. Before: %d, After: %d (Merged: %d)",
            time.perf_counter() - t_start,
            self.stats["entities_before_resolution"],
            self.stats["entities_after_resolution"],
            self.stats["entities_merged"],
        )
        return mapping
