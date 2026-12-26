"""Static defaults: entity types, ontology, fine-type rules and capability flags."""

from __future__ import annotations

from typing import Dict, List, Tuple

COARSE_TYPES = ("PER", "ORG", "LOC", "MISC")


DEFAULT_FINE_TYPE_RULES: Dict[str, List[Tuple[str, str]]] = {
    "ORG": [
        (
            r"\b(university|college|institute|school|academy)\b",
            "EducationalInstitution",
        ),
        (
            r"\b(inc|corp|corporation|company|co|ltd|llc|plc|group|bank|airlines?)\b",
            "Company",
        ),
        (r"\b(fc|united|club|team|rovers|athletic)\b", "SportsTeam"),
        (
            r"\b(party|congress|parliament|senate|ministry|department|government|council)\b",
            "GovernmentalBody",
        ),
        (r"\b(records|studios?|pictures|entertainment|press|media)\b", "MediaCompany"),
    ],
    "LOC": [
        (
            r"\b(river|lake|sea|ocean|mountain|mount|mt|island|islands|valley|bay|gulf|desert)\b",
            "GeographicFeature",
        ),
        (
            r"\b(county|province|state|district|prefecture|region|territory)\b",
            "AdministrativeRegion",
        ),
        (r"\b(city|town|village|borough)\b", "Settlement"),
    ],
    "MISC": [
        (
            r"\b(war|battle|siege|revolution|treaty|olympics|cup|championship|festival|festivals)\b",
            "Event",
        ),
        (
            r"\b(language|english|french|german|spanish|russian|chinese|japanese)\b",
            "Language",
        ),
        (r"\b(award|prize|medal|order)\b", "Award"),
        (
            r"\b(film|movie|novel|book|album|song|series|show|play|opera|"
            r"symphony|painting|sculpture|poem|essay|thesis|paper|report)\b",
            "Work",
        ),
        (
            r"\b(the\s+)?(godfather|matrix|avatar|inception|titanic|"
            r"harry\s+potter|lord\s+of\s+the\s+rings)\b",
            "Work",
        ),
    ],
    "PER": [],
}


DEFAULT_ONTOLOGY: Dict[str, Dict[str, List[str]]] = {
    "place of birth": {"domain": ["PER"], "range": ["LOC"]},
    "place of death": {"domain": ["PER"], "range": ["LOC"]},
    "country of citizenship": {"domain": ["PER"], "range": ["LOC"]},
    "residence": {"domain": ["PER"], "range": ["LOC"]},
    "educated at": {"domain": ["PER"], "range": ["ORG"]},
    "employer": {"domain": ["PER"], "range": ["ORG"]},
    "member of": {"domain": ["PER", "ORG"], "range": ["ORG"]},
    "member of political party": {"domain": ["PER"], "range": ["ORG"]},
    "member of sports team": {"domain": ["PER"], "range": ["ORG"]},
    "spouse": {"domain": ["PER"], "range": ["PER"]},
    "child": {"domain": ["PER"], "range": ["PER"]},
    "father": {"domain": ["PER"], "range": ["PER"]},
    "mother": {"domain": ["PER"], "range": ["PER"]},
    "sibling": {"domain": ["PER"], "range": ["PER"]},
    "headquarters location": {"domain": ["ORG"], "range": ["LOC"]},
    "country": {"domain": ["PER", "ORG", "LOC", "MISC"], "range": ["LOC"]},
    "located in the administrative territorial entity": {
        "domain": ["LOC", "ORG"],
        "range": ["LOC"],
    },
    "capital": {"domain": ["LOC"], "range": ["LOC"]},
    "capital of": {"domain": ["LOC"], "range": ["LOC"]},
    "contains administrative territorial entity": {"domain": ["LOC"], "range": ["LOC"]},
    "parent organization": {"domain": ["ORG"], "range": ["ORG"]},
    "subsidiary": {"domain": ["ORG"], "range": ["ORG"]},
    "founded by": {"domain": ["ORG"], "range": ["PER", "ORG"]},
    "founder": {"domain": ["ORG"], "range": ["PER"]},
    "owned by": {"domain": ["ORG", "MISC"], "range": ["PER", "ORG"]},
    "participant of": {"domain": ["PER", "ORG"], "range": ["MISC"]},
    "participant": {"domain": ["MISC"], "range": ["PER", "ORG"]},
    "part of": {
        "domain": ["PER", "ORG", "LOC", "MISC"],
        "range": ["PER", "ORG", "LOC", "MISC"],
    },
    "author": {"domain": ["MISC"], "range": ["PER"], "domain_fine": ["Work"]},
    "director": {"domain": ["MISC"], "range": ["PER"], "domain_fine": ["Work"]},
    "performer": {"domain": ["MISC"], "range": ["PER", "ORG"], "domain_fine": ["Work"]},
    "followed by": {"domain": ["MISC"], "range": ["MISC"]},
    "follows": {"domain": ["MISC"], "range": ["MISC"]},
    "league": {"domain": ["ORG"], "range": ["ORG", "MISC"]},
}


DEFAULT_FUNCTIONAL_PREDICATES: List[str] = [
    "place of birth",
    "place of death",
    "father",
    "mother",
    "headquarters location",
    "capital of",
]


DEFAULT_ASYMMETRIC_PREDICATES: List[str] = [
    "father",
    "mother",
    "child",
    "parent organization",
    "subsidiary",
    "founded by",
    "capital of",
    "followed by",
    "follows",
]

RECOMMENDED_NER_THRESHOLDS = {
    "PERSON": 0.55,
    "GPE": 0.45,
    "ORG": 0.45,
    "LOC": 0.40,
    "FAC": 0.40,
    "NORP": 0.55,
    "LANGUAGE": 0.65,
    "EVENT": 0.50,
    "LAW": 0.50,
    "PRODUCT": 0.40,
    "WORK_OF_ART": 0.45,
}


FINE_TYPE_DEFAULTS = {
    "PER": "Person",
    "ORG": "Organization",
    "LOC": "Location",
    "MISC": "Miscellaneous",
}


NLP_REQUIRED_COLUMNS = ("document_id", "sentences", "mentions", "tokens")


CAPABILITIES = {
    "sampling": "random_without_replacement_index_or_reservoir",
    "cleaning": "spark_sql_regex_not_spark_nlp",
    "references_and_citations": "extracted_to_separate_columns_when_markup_present_in_source_text",
    "sentence_detector_and_tokenizer": "spark_nlp_SentenceDetector_Tokenizer",
    "ner": "spark_nlp_NerDLModel_with_glove_embeddings",
    "entity_typing": "rule_based_only_context_based_not_implemented",
    "coreference": "auto_fastcoref_on_cuda_else_rule_antecedent_ranking_minhash_lsh_hac_on_cpu",
    "relation_extraction": "optional_rebel_sentence_level_backend_requires_torch_transformers",
    "confidence_filtering": "heuristic_thresholds_uncalibrated",
    "entity_resolution": "exact_string_alias_semantic_coreference_with_guards",
    "deduplication": "triple_merge_with_evidence_aggregation",
    "schema_validation": "ontology_domain_range_with_quarantine",
    "knowledge_fusion": "dedup_evidence_aggregation_conflict_detection_no_resolution",
    "knowledge_evolution": "registry_raw_store_interval_history_changelog",
    "evaluation": "omitted",
}
