from __future__ import annotations

import json
import logging
from typing import Any, TextIO

from .errors import WorkerError, invalid_request
from .worker import InferenceWorker

LOGGER = logging.getLogger(__name__)


def handle_line(line: str, worker: InferenceWorker) -> dict[str, Any]:
    request_id: Any = None
    try:
        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            raise invalid_request(
                "JSONを解析できません。",
                {"line": exc.lineno, "column": exc.colno, "reason": exc.msg},
            ) from exc
        if not isinstance(request, dict):
            raise invalid_request("requestはJSON objectにしてください。")
        request_id = request.get("id")
        if "id" not in request or isinstance(request_id, (dict, list)):
            raise invalid_request("idにはJSON scalarを指定してください。")
        unexpected = sorted(set(request) - {"id", "method", "params"})
        if unexpected:
            raise invalid_request("requestに未対応のフィールドがあります。", {"unexpected": unexpected})
        method = request.get("method")
        if not isinstance(method, str) or not method:
            raise invalid_request("methodには空でない文字列を指定してください。")
        if "params" not in request or not isinstance(request["params"], dict):
            raise invalid_request("paramsにはJSON objectを指定してください。")
        result = worker.dispatch(method, request["params"])
        return {"id": request_id, "ok": True, "result": result}
    except WorkerError as exc:
        return {"id": request_id, "ok": False, "error": exc.as_dict()}
    except Exception as exc:  # Why not expose a traceback on stdout: stdout is the machine protocol.
        LOGGER.exception("Unhandled worker error")
        error = WorkerError(
            "internal_error",
            "worker内部で予期しないエラーが発生しました。",
            {"reason": f"{type(exc).__name__}: {exc}"},
        )
        return {"id": request_id, "ok": False, "error": error.as_dict()}


def serve(stdin: TextIO, stdout: TextIO, worker: InferenceWorker | None = None) -> None:
    active_worker = worker or InferenceWorker()
    for line in stdin:
        if not line.strip():
            continue
        response = handle_line(line, active_worker)
        stdout.write(json.dumps(response, ensure_ascii=False, separators=(",", ":")) + "\n")
        stdout.flush()
