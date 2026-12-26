"""Pipeline configuration dataclass and its validation."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

from eskg.model.constants import (
    DEFAULT_ASYMMETRIC_PREDICATES,
    DEFAULT_FUNCTIONAL_PREDICATES,
)


@dataclass
class Config:
    dataset_name: str = "wikimedia/wikipedia"
    dataset_config: str = "20231101.en"
    hf_token: Optional[str] = None
    output_dir: str = "data/output"
    store_dir: Optional[str] = None
    snapshot_id: Optional[str] = None

    sample_size: int = 10_000
    seed: int = 42
    sampling_mode: str = "index"
    sample_from_manifest: Optional[str] = None
    reuse_existing_sample: bool = False
    export_cooccurrence_candidates: bool = True
    write_batch_size: int = 1000

    min_chars: int = 10_000
    max_chars: int = 50_000
    survey_min_chars: int = 20_000
    survey_max_chars: int = 50_000

    spark_partitions: int = 8
    auto_broadcast_join_threshold: float = 10485760
    driver_memory: str = "8g"
    nlp_worker_cores: int = 2
    nlp_doc_batches: int = 10
    nlp_docs_per_batch: int = 800
    resume_nlp_batches: bool = True
    nlp_worker_script: Optional[str] = None
    nlp_worker_memory: Optional[str] = None
    nlp_worker_retries: int = 1
    nlp_worker_timeout: int = 0
    save_tokens: bool = True
    ner_model: str = "onto_100"
    embeddings_model: str = "glove_100d"
    pos_model: str = "pos_anc"
    dep_model: str = "dependency_conllu"

    ner_confidence_thresholds: Optional[Dict[str, float]] = None
    ner_conf_mode: bool = False
    ner_conf_quantile: float = 0.10
    ner_conf_floor: float = 0.40
    ner_conf_cap: float = 0.75
    ner_conf_min_n: int = 500
    ner_conf_step: float = 0.05
    ner_confidence_default: float = 0.50

    drop_mentions_below_threshold: bool = True
    min_mention_chars: int = 2

    relation_backend: str = "auto"
    relation_dep_max_path: int = 8
    relation_model: str = "Babelscape/rebel-large"
    relation_precision: str = "auto"
    relation_batch_size: int = 32
    relation_num_beams: int = 1
    relation_max_input_tokens: int = 256
    relation_max_new_tokens: int = 128
    relation_max_sentences: int = 0
    relation_min_sentence_chars: int = 15
    relation_max_sentence_chars: int = 1200
    relation_device: str = "auto"
    relation_partitions: int = 1
    relation_min_sequence_probability: float = 0.4
    relation_pattern_max_gap: int = 100
    max_evidence_per_triple: int = 5
    relation_token_budget: int = 16384
    relation_checkpoint_sentences: int = 4000
    relation_dedup_sentences: bool = True

    coref_backend: str = "auto"
    coref_device: str = "auto"
    coref_num_perm: int = 64
    coref_lsh_bands: int = 32
    coref_min_antecedent_score: float = 0.5
    coref_max_antecedents: int = 3
    coref_hac_distance: float = 0.4

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_device: str = "auto"
    embedding_batch_size: int = 64
    string_similarity_threshold: float = 0.93
    semantic_similarity_threshold: float = 0.85
    semantic_top_k: int = 5
    semantic_max_cells: int = 40_000_000
    max_block_size: int = 400
    max_cluster_size: int = 60
    enable_semantic_resolution: bool = True
    enable_string_resolution: bool = True
    enable_alias_containment: bool = True
    semantic_require_token_overlap: bool = False
    unknown_predicate_policy: str = "quarantine"

    ontology_path: Optional[str] = None
    functional_predicates: List[str] = field(default_factory=lambda: list(DEFAULT_FUNCTIONAL_PREDICATES))
    asymmetric_predicates: List[str] = field(default_factory=lambda: list(DEFAULT_ASYMMETRIC_PREDICATES))
    fine_type_rules_path: Optional[str] = None

    evolution_scope: str = "additive"
    run_phases: str = "1,2,3"
    monitor_resources: bool = True

    def resolved_store_dir(self) -> str:
        return self.store_dir or os.path.join(self.output_dir, "store")

    def resolved_snapshot_id(self) -> str:
        if self.snapshot_id:
            return self.snapshot_id
        return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    def validate(self) -> None:
        if self.sample_size <= 0:
            raise ValueError("sample_size must be positive")
        if self.nlp_doc_batches < 1:
            raise ValueError("nlp_doc_batches must be at least 1")
        if self.nlp_worker_retries < 0:
            raise ValueError("nlp_worker_retries must not be negative")
        if self.sampling_mode not in {"index", "reservoir"}:
            raise ValueError("sampling_mode must be 'index' or 'reservoir'")
        if self.relation_backend not in {"auto", "dep", "rebel", "pattern", "none"}:
            raise ValueError("relation_backend must be one of: auto, dep, rebel, pattern, none")
        if self.coref_backend not in {"auto", "none", "fastcoref", "rule"}:
            raise ValueError("coref_backend must be one of: auto, none, fastcoref, rule")
        if self.coref_device not in {"auto", "cpu", "cuda"}:
            raise ValueError("coref_device must be one of: auto, cpu, cuda")
        if self.coref_num_perm % self.coref_lsh_bands != 0:
            raise ValueError("coref_num_perm must be divisible by coref_lsh_bands")
        if self.unknown_predicate_policy not in {"quarantine", "flag"}:
            raise ValueError("unknown_predicate_policy must be 'quarantine' or 'flag'")
        if self.evolution_scope not in {"additive", "manifest"}:
            raise ValueError("evolution_scope must be 'additive' or 'manifest'")
        if self.embedding_device not in {"auto", "cpu", "cuda"}:
            raise ValueError("embedding_device must be one of: auto, cpu, cuda")
        if self.evolution_scope == "manifest" and not self.sample_from_manifest:
            raise ValueError("evolution_scope='manifest' requires sample_from_manifest")
        if not 0.0 < self.ner_conf_quantile < 1.0:
            raise ValueError("ner_conf_quantile must be in (0, 1)")
        if self.ner_conf_floor > self.ner_conf_cap or self.ner_conf_step <= 0:
            raise ValueError("invalid ner_conf_floor/ner_conf_cap/ner_conf_step")

        phases = {p.strip() for p in self.run_phases.split(",") if p.strip()}
        if not phases or not phases <= {"1", "2", "3"}:
            raise ValueError("run_phases must be a comma separated subset of 1,2,3")

    def phases(self) -> set:
        return {p.strip() for p in self.run_phases.split(",") if p.strip()}
