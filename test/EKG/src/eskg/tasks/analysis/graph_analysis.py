"""Offline analysis of the Gephi export: graph statistics, GEXF export and link prediction baselines."""

from __future__ import annotations

import glob
import os
import random
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from eskg.utils.log import LOGGER

LINK_PREDICTION_METHODS = (
    "Adamic-Adar",
    "Resource Allocation",
    "Preferential Attachment",
)


def load_gephi_part(gephi_dir: str, kind: str) -> pd.DataFrame:
    parts = sorted(glob.glob(os.path.join(gephi_dir, kind, "part-*.csv")))
    if not parts:
        raise FileNotFoundError(f"No CSV parts found for {kind} in directory: {gephi_dir}/{kind}/")
    return pd.concat(
        [pd.read_csv(path, escapechar="\\", on_bad_lines="warn") for path in parts],
        ignore_index=True,
    )


def load_gephi_tables(gephi_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    nodes = load_gephi_part(gephi_dir, "nodes").dropna(subset=["Id"]).drop_duplicates("Id")
    edges = load_gephi_part(gephi_dir, "edges")
    return nodes, edges


def summarize_graph(nodes: pd.DataFrame, edges: pd.DataFrame) -> Dict[str, object]:
    edge_nodes = set(edges["Source"].dropna()) | set(edges["Target"].dropna())
    all_nodes = set(nodes["Id"].dropna())
    isolated = nodes[nodes["degree"] == 0]
    degree_by_type = nodes.groupby("Type")["degree"].agg(["count", "mean", "median", "min", "max"])
    isolated_ratio = nodes.assign(isolated=nodes["degree"] == 0).groupby("Type")["isolated"].mean().mul(100)

    typed_edges = (
        edges.merge(nodes[["Id", "Type"]], left_on="Source", right_on="Id")
        .rename(columns={"Type": "subject_type"})
        .drop(columns=["Id"])
        .merge(nodes[["Id", "Type"]], left_on="Target", right_on="Id")
        .rename(columns={"Type": "object_type"})
        .drop(columns=["Id"])
    )
    edge_type_distribution = (
        typed_edges.groupby(["Label", "subject_type", "object_type"])
        .size()
        .sort_values(ascending=False)
        .reset_index(name="count")
    )
    top_nodes = nodes.nlargest(20, "degree")[["Id", "Label", "Type", "degree"]]

    return {
        "total_nodes": len(all_nodes),
        "nodes_present_in_edges": len(all_nodes & edge_nodes),
        "isolated_nodes": len(all_nodes - edge_nodes),
        "edge_nodes_missing_from_nodes": len(edge_nodes - all_nodes),
        "isolated_by_type": isolated["Type"].value_counts().to_dict(),
        "isolated_ratio_percent_by_type": isolated_ratio.round(2).to_dict(),
        "degree_by_type": degree_by_type.to_dict(orient="index"),
        "edge_label_counts": edges["Label"].value_counts().to_dict(),
        "edge_type_distribution": edge_type_distribution.to_dict(orient="records"),
        "top_nodes_by_degree": top_nodes.to_dict(orient="records"),
    }


def build_graph(nodes: pd.DataFrame, edges: pd.DataFrame, seed: int = 42) -> Tuple[nx.MultiDiGraph, int]:
    valid_edges = edges[edges["Source"].isin(nodes["Id"]) & edges["Target"].isin(nodes["Id"])]
    rng = np.random.default_rng(seed)
    graph = nx.MultiDiGraph()
    for row in nodes.itertuples(index=False):
        graph.add_node(
            row.Id,
            label=str(row.Label),
            entity_type=str(row.Type),
            fine_type=str(row.fine_type),
            frequency=int(row.frequency),
            degree=int(row.degree),
            viz={
                "position": {
                    "x": float(rng.uniform(-100, 100)),
                    "y": float(rng.uniform(-100, 100)),
                    "z": 0.0,
                }
            },
        )
    for row in valid_edges.itertuples(index=False):
        graph.add_edge(
            row.Source,
            row.Target,
            key=row.triple_id,
            label=str(row.Label),
            weight=float(row.Weight),
        )
    return graph, len(valid_edges)


def export_gexf(graph: nx.MultiDiGraph, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    nx.write_gexf(graph, path, version="1.2draft")
    LOGGER.info(
        "GEXF written to %s (%d nodes, %d edges)",
        path,
        graph.number_of_nodes(),
        graph.number_of_edges(),
    )


def summarize_extraction_methods(triples_dir: str) -> Dict[str, int]:
    triples = pd.read_parquet(triples_dir)
    exploded = triples["evidence"].explode().dropna()
    evidence = pd.DataFrame(exploded.tolist())
    if "extraction_method" not in evidence.columns:
        raise KeyError(f"Column 'extraction_method' not found. Available keys: {evidence.columns.tolist()}")
    return {str(k): int(v) for k, v in evidence["extraction_method"].value_counts().items()}


def evaluate_link_prediction(
    graph: nx.Graph,
    num_test_edges: int = 100,
    k: int = 10,
    seed: int = 42,
    num_negatives: int = 99,
) -> Dict[str, object]:
    undirected = nx.Graph(graph)
    nodes_list = list(undirected.nodes())
    edges_list = list(undirected.edges())
    num_test_edges = min(num_test_edges, len(edges_list))

    rng = random.Random(seed)
    test_edges = rng.sample(edges_list, num_test_edges)
    train = undirected.copy()
    train.remove_edges_from(test_edges)

    reciprocal_ranks: Dict[str, List[float]] = {m: [] for m in LINK_PREDICTION_METHODS}
    hits: Dict[str, int] = {m: 0 for m in LINK_PREDICTION_METHODS}
    LOGGER.info("Evaluating %d edges with link prediction heuristics", num_test_edges)

    for u, v in test_edges:
        u_neighbors = set(train.neighbors(u)) if u in train else set()
        negatives = [n for n in nodes_list if n != u and n != v and n not in u_neighbors]
        if len(negatives) > num_negatives:
            negatives = rng.sample(negatives, num_negatives)
        candidates = negatives + [v]

        u_degree = train.degree(u) if u in train else 0
        aa_scores: Dict[object, float] = {}
        ra_scores: Dict[object, float] = {}
        pa_scores: Dict[object, float] = {}
        for cand in candidates:
            cand_degree = train.degree(cand) if cand in train else 0
            cand_neighbors = set(train.neighbors(cand)) if cand in train else set()
            pa_scores[cand] = u_degree * cand_degree
            aa = 0.0
            ra = 0.0
            for w in u_neighbors & cand_neighbors:
                w_degree = train.degree(w)
                if w_degree > 1:
                    aa += 1.0 / np.log(w_degree)
                    ra += 1.0 / w_degree
            aa_scores[cand] = aa
            ra_scores[cand] = ra

        for method, scores in zip(LINK_PREDICTION_METHODS, (aa_scores, ra_scores, pa_scores)):
            ranked = sorted(candidates, key=lambda x: (scores[x], rng.random()), reverse=True)
            rank = ranked.index(v) + 1
            reciprocal_ranks[method].append(1.0 / rank)
            if rank <= k:
                hits[method] += 1

    density = nx.density(graph)
    return {
        "graph_density": density,
        "graph_is_sparse": density < 0.01,
        "num_test_edges": num_test_edges,
        "k": k,
        "methods": {
            m: {
                "mrr": float(np.mean(reciprocal_ranks[m])) if reciprocal_ranks[m] else 0.0,
                f"hits_at_{k}": hits[m] / num_test_edges if num_test_edges else 0.0,
            }
            for m in LINK_PREDICTION_METHODS
        },
    }
