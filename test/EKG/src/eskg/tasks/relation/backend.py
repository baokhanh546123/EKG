"""Relation backend selection."""

from __future__ import annotations

from typing import Tuple

from eskg.model.config import Config


def resolve_relation_backend(config: "Config") -> Tuple[str, str]:
    backend = config.relation_backend
    if backend != "auto":
        return backend, "configured"
    cuda = False
    try:
        import torch

        cuda = torch.cuda.is_available()
    except ImportError:
        pass
    if config.relation_device == "cuda" or (config.relation_device == "auto" and cuda):
        if cuda:
            return "rebel", "CUDA available"
    return "dep", "CPU path: Spark NLP Shortest Dependency Path"
