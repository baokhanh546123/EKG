"""Progress bar helpers."""

from __future__ import annotations

import sys

from tqdm.auto import tqdm


def create_phase_bar(total_stages: int, desc: str) -> tqdm:
    return tqdm(
        total=total_stages,
        desc=desc,
        unit="stage",
        file=sys.stdout,
        dynamic_ncols=True,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} stages [{elapsed}<{remaining}] {postfix}",
    )
