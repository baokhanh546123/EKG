"""Job that analyses a finished run from its Gephi export."""

from __future__ import annotations

import os
from typing import Dict, Optional

from eskg.tasks.analysis.graph_analysis import (
    build_graph,
    evaluate_link_prediction,
    export_gexf,
    load_gephi_tables,
    summarize_extraction_methods,
    summarize_graph,
)
from eskg.utils.io import write_json
from eskg.utils.log import LOGGER


def run_analysis(
    gephi_dir: str,
    triples_dir: Optional[str] = None,
    gexf_path: Optional[str] = None,
    report_path: Optional[str] = None,
    num_test_edges: int = 100,
    k: int = 10,
    seed: int = 42,
) -> Dict[str, object]:
    nodes, edges = load_gephi_tables(gephi_dir)
    LOGGER.info("Loaded %d nodes and %d edges from %s", len(nodes), len(edges), gephi_dir)

    report: Dict[str, object] = {"graph": summarize_graph(nodes, edges)}
    graph, valid_edges = build_graph(nodes, edges, seed=seed)
    report["valid_edges_after_node_filter"] = valid_edges

    if gexf_path:
        export_gexf(graph, gexf_path)
        report["gexf_path"] = gexf_path
    if triples_dir:
        report["extraction_methods"] = summarize_extraction_methods(triples_dir)

    report["link_prediction"] = evaluate_link_prediction(graph, num_test_edges=num_test_edges, k=k, seed=seed)

    target = report_path or os.path.join(os.path.dirname(os.path.abspath(gephi_dir)), "analysis_report.json")
    write_json(target, report)
    LOGGER.info("Analysis report written to %s", target)
    return report
