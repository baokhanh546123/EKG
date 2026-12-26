"""Rule based coreference: antecedent ranking, MinHash LSH and clustering."""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

COREF_PRIME = 2147483647


COREF_STOPWORDS = {"of", "and", "for", "the", "de", "la", "le", "von", "van"}


COREF_PER_HONORIFICS = {
    "mr",
    "mrs",
    "ms",
    "dr",
    "prof",
    "sir",
    "dame",
    "lord",
    "lady",
    "president",
    "king",
    "queen",
    "prince",
    "princess",
    "general",
    "gen",
    "captain",
    "capt",
    "col",
}


COREF_ORG_SUFFIXES = {"inc", "ltd", "llc", "corp", "co", "plc", "gmbh"}


COREF_CONFLICT = -1.0


def coref_tokens(key, coarse_type):
    tokens = key.split() if key else []
    if coarse_type == "PER":
        tokens = [t for t in tokens if t not in COREF_PER_HONORIFICS]
    elif coarse_type == "ORG":
        tokens = [t for t in tokens if t not in COREF_ORG_SUFFIXES]
    return tuple(tokens)


def coref_initials(tokens):
    letters = [t[0] for t in tokens if t and t not in COREF_STOPWORDS and t[0].isalnum()]
    return "".join(letters)


def coref_shingles(tokens):
    shingles = set(tokens)
    if len(tokens) >= 2:
        shingles.add("#acr:" + coref_initials(tokens))
    elif len(tokens) == 1 and 2 <= len(tokens[0]) <= 6:
        shingles.add("#acr:" + tokens[0])
    return shingles


def coref_signature(shingles, a, b):
    values = np.fromiter(
        (zlib.crc32(s.encode("utf-8")) % COREF_PRIME for s in shingles),
        dtype=np.int64,
        count=len(shingles),
    )
    return ((a[:, None] * values[None, :] + b[:, None]) % COREF_PRIME).min(axis=1)


def coref_lsh_pairs(signatures, bands):
    rows = signatures.shape[1] // bands
    pairs = set()
    for band in range(bands):
        buckets = {}
        chunk = signatures[:, band * rows : (band + 1) * rows]
        for idx in range(chunk.shape[0]):
            buckets.setdefault(chunk[idx].tobytes(), []).append(idx)
        for members in buckets.values():
            for x in range(len(members)):
                for y in range(x + 1, len(members)):
                    pairs.add((members[x], members[y]))
    return pairs


def coref_pair_score(tok_a, tok_b, coarse_type):
    if tok_a == tok_b:
        return 1.0
    short, long_ = (tok_a, tok_b) if len(tok_a) <= len(tok_b) else (tok_b, tok_a)
    if not short:
        return 0.0
    if len(short) == 1 and len(long_) >= 2 and short[0] == coref_initials(long_) and len(short[0]) >= 2:
        return 0.9
    if coarse_type == "PER":
        if len(short) >= 2:
            if short[0] == long_[0] and short[-1] == long_[-1]:
                return 0.95
            return COREF_CONFLICT
        if len(long_) >= 2:
            if short[0] == long_[-1]:
                return 0.85
            if short[0] == long_[0]:
                return 0.70
        return 0.0
    if set(short) <= set(long_):
        return 0.6 + 0.3 * len(short) / len(long_)
    if len(short) >= 2 and len(long_) >= 2 and set(short) & set(long_):
        return COREF_CONFLICT
    return 0.0


def coref_cluster_document(pdf, params):
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    columns = ["document_id", "cluster_id", "span_begin", "span_end"]
    empty = pd.DataFrame(
        {
            "document_id": pd.Series(dtype="object"),
            "cluster_id": pd.Series(dtype="int32"),
            "span_begin": pd.Series(dtype="int32"),
            "span_end": pd.Series(dtype="int32"),
        }
    )
    pdf = pdf[pdf["entity_key"].notna()].sort_values("begin", kind="stable")
    if len(pdf) < 2:
        return empty
    doc_id = pdf["document_id"].iloc[0]

    nodes = {}
    node_of_row = []
    for key, ctype, sent in zip(pdf["entity_key"], pdf["coarse_type"], pdf["sentence_id"]):
        ident = (ctype, key)
        if ident not in nodes:
            nodes[ident] = {
                "id": len(nodes),
                "type": ctype,
                "tokens": coref_tokens(key, ctype),
                "sentence": int(sent) if pd.notna(sent) else 0,
            }
        node_of_row.append(nodes[ident]["id"])
    node_list = sorted(nodes.values(), key=lambda n: n["id"])
    count = len(node_list)
    if count < 2:
        return empty

    num_perm, bands = params["num_perm"], params["bands"]
    rng = np.random.RandomState(params["seed"])
    a = rng.randint(1, COREF_PRIME, size=num_perm, dtype=np.int64)
    b = rng.randint(0, COREF_PRIME, size=num_perm, dtype=np.int64)
    usable = [n for n in node_list if n["tokens"]]
    if len(usable) < 2:
        return empty
    signatures = np.stack([coref_signature(coref_shingles(n["tokens"]), a, b) for n in usable])
    candidates = coref_lsh_pairs(signatures, bands)

    conflicts = set()
    ranked = {}
    for x, y in candidates:
        first, second = sorted((usable[x], usable[y]), key=lambda n: n["id"])
        if first["type"] != second["type"]:
            continue
        score = coref_pair_score(first["tokens"], second["tokens"], first["type"])
        if score == COREF_CONFLICT:
            conflicts.add((first["id"], second["id"]))
        elif score >= params["min_score"]:
            gap = abs(second["sentence"] - first["sentence"])
            ranked.setdefault(second["id"], []).append((-score, gap, -first["id"], first["id"]))
    edges = {}
    for anaphor, options in ranked.items():
        for rank, (neg_score, _, _, antecedent) in enumerate(sorted(options)[: params["max_antecedents"]]):
            edges[(antecedent, anaphor)] = -neg_score - 0.01 * rank
    if not edges:
        return empty

    parent = list(range(count))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in edges:
        parent[find(i)] = find(j)
    components = {}
    for i in range(count):
        components.setdefault(find(i), []).append(i)

    node_cluster = {}
    next_cluster = 0
    for members in components.values():
        if len(members) < 2:
            continue
        index = {node: pos for pos, node in enumerate(members)}
        size = len(members)
        dist = np.ones((size, size), dtype=np.float64)
        np.fill_diagonal(dist, 0.0)
        for (i, j), score in edges.items():
            if i in index and j in index:
                dist[index[i], index[j]] = dist[index[j], index[i]] = 1.0 - score
        for i, j in conflicts:
            if i in index and j in index:
                dist[index[i], index[j]] = dist[index[j], index[i]] = 2.0
        if size == 2:
            labels = np.array([1, 1]) if dist[0, 1] <= params["hac_distance"] else np.array([1, 2])
        else:
            labels = fcluster(
                linkage(squareform(dist, checks=False), method="average"),
                t=params["hac_distance"],
                criterion="distance",
            )
        grouped = {}
        for node, label in zip(members, labels):
            grouped.setdefault(int(label), []).append(node)
        for group in grouped.values():
            if len(group) >= 2:
                for node in group:
                    node_cluster[node] = next_cluster
                next_cluster += 1
    if not node_cluster:
        return empty

    rows = []
    for node, begin, end in zip(node_of_row, pdf["begin"], pdf["end"]):
        if node in node_cluster:
            rows.append((doc_id, node_cluster[node], int(begin), int(end) + 1))
    if not rows:
        return empty
    return pd.DataFrame(rows, columns=columns).astype(
        {"cluster_id": "int32", "span_begin": "int32", "span_end": "int32"}
    )
