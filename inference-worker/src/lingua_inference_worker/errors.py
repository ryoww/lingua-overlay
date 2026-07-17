from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class WorkerError(Exception):
    code: str
    message: str
    details: Any = None

    def as_dict(self) -> dict[str, Any]:
        error: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.details is not None:
            error["details"] = self.details
        return error


def invalid_request(message: str, details: Any = None) -> WorkerError:
    return WorkerError("invalid_request", message, details)
