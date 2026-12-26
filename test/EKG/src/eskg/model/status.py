from __future__ import annotations

from typing import Dict

from eskg.utils.io import utc_now_iso, write_json


class StageStatus:
    IMPLEMENTED = "implemented"
    SKIPPED = "skipped"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"


class RunReport:
    def __init__(self, path: str):
        self.path = path
        self.payload: Dict[str, object] = {"started_at": utc_now_iso(), "stages": {}}

    def stage(self, name: str, status: str, **details: object) -> None:
        self.payload["stages"][name] = {"status": status, **details}
        self.flush()

    def set(self, key: str, value: object) -> None:
        self.payload[key] = value
        self.flush()

    def flush(self) -> None:
        write_json(self.path, self.payload)
