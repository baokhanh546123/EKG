"""Pipeline fingerprint used to decide when documents must be reprocessed."""

from __future__ import annotations

import hashlib
import json

from eskg.tasks.coref.resolver import resolve_coref_backend
from eskg.tasks.relation.backend import resolve_relation_backend


def pipeline_fingerprint(config) -> str:
    backend = resolve_relation_backend(config)[0]
    coref_backend = resolve_coref_backend(config)[0]
    payload = {
        "ner_model": config.ner_model,
        "embeddings_model": config.embeddings_model,
        "pos_model": config.pos_model,
        "dep_model": config.dep_model,
        "relation_backend": backend,
        "relation_model": config.relation_model if backend == "rebel" else None,
        "relation_pattern_max_gap": config.relation_pattern_max_gap if backend == "pattern" else None,
        "relation_dep_max_path": config.relation_dep_max_path if backend == "dep" else None,
        "relation_min_sentence_chars": config.relation_min_sentence_chars,
        "relation_max_sentence_chars": config.relation_max_sentence_chars,
        "coref_backend": coref_backend,
        "coref_params": (
            [
                config.coref_num_perm,
                config.coref_lsh_bands,
                config.coref_min_antecedent_score,
                config.coref_max_antecedents,
                config.coref_hac_distance,
                config.seed,
            ]
            if coref_backend == "rule"
            else None
        ),
        "min_chars": config.min_chars,
        "max_chars": config.max_chars,
        "min_mention_chars": config.min_mention_chars,
        "ner_confidence_spec": [
            config.ner_confidence_thresholds,
            config.ner_conf_mode,
            config.ner_conf_quantile,
            config.ner_conf_floor,
            config.ner_conf_cap,
            config.ner_conf_min_n,
            config.ner_conf_step,
            config.ner_confidence_default,
        ],
        "ner_confidence_mode": "include_confidence_v1",
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
