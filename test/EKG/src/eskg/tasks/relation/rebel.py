"""REBEL output parsing and token-budget batching."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple


def parse_rebel_tokens(tokens: Sequence[str], logprobs: Sequence[float], to_string) -> List[Dict[str, object]]:
    triples: List[Dict[str, object]] = []
    head: List[str] = []
    head_lp: List[float] = []
    tail: List[str] = []
    tail_lp: List[float] = []
    rel: List[str] = []
    rel_lp: List[float] = []
    state = "x"

    def emit() -> None:
        h = to_string(head).strip()
        r = to_string(rel).strip()
        t = to_string(tail).strip()
        if h and r and t:
            values = head_lp + tail_lp + rel_lp
            probability = math.exp(sum(values) / len(values)) if values else float("nan")
            triples.append({"head": h, "type": r, "tail": t, "probability": probability})

    for token, lp in zip(tokens, logprobs):
        if token == "</s>":
            break
        if token in ("<s>", "<pad>"):
            continue
        if token == "<triplet>":
            state = "t"
            if rel:
                emit()
                rel, rel_lp = [], []
            head, head_lp = [], [lp]
        elif token == "<subj>":
            state = "s"
            if rel:
                emit()
            tail, tail_lp = [], [lp]
        elif token == "<obj>":
            state = "o"
            rel, rel_lp = [], [lp]
        elif state == "t":
            head.append(token)
            head_lp.append(lp)
        elif state == "s":
            tail.append(token)
            tail_lp.append(lp)
        elif state == "o":
            rel.append(token)
            rel_lp.append(lp)
    if head and rel and tail:
        emit()
    return triples


def plan_token_batches(
    lengths: Sequence[int],
    token_budget: int,
    max_batch: int,
) -> List[Tuple[int, int]]:

    batches = []
    start = 0
    total = len(lengths)

    while start < total:
        end = start
        max_length = 0

        while end < total and (end - start) < max_batch:
            candidate_length = max(1, int(lengths[end]))
            candidate_max = max(max_length, candidate_length)
            candidate_cost = candidate_max * (end - start + 1)

            if end > start and candidate_cost > token_budget:
                break

            max_length = candidate_max
            end += 1

        batches.append((start, end))
        start = end

    return batches
