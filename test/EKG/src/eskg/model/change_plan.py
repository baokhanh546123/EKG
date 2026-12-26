"""Change plan produced by the document registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class ChangePlan:
    new_ids: List[str] = field(default_factory=list)
    changed_ids: List[str] = field(default_factory=list)
    reprocess_ids: List[str] = field(default_factory=list)
    unchanged_ids: List[str] = field(default_factory=list)
    reactivated_ids: List[str] = field(default_factory=list)
    removed_ids: List[str] = field(default_factory=list)
    removal_reasons: Dict[str, str] = field(default_factory=dict)

    def ids_to_process(self) -> List[str]:
        return sorted(set(self.new_ids) | set(self.changed_ids) | set(self.reprocess_ids) | set(self.reactivated_ids))

    def ids_to_drop_from_store(self) -> List[str]:
        return sorted(
            set(self.changed_ids) | set(self.reprocess_ids) | set(self.reactivated_ids) | set(self.removed_ids)
        )

    def summary(self) -> Dict[str, int]:
        return {
            "new": len(self.new_ids),
            "changed": len(self.changed_ids),
            "reprocess_pipeline_changed": len(self.reprocess_ids),
            "unchanged": len(self.unchanged_ids),
            "reactivated": len(self.reactivated_ids),
            "removed": len(self.removed_ids),
        }
