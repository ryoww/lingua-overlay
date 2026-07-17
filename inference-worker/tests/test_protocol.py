from __future__ import annotations

import io
import json
import unittest

from lingua_inference_worker.protocol import handle_line, serve
from lingua_inference_worker.worker import InferenceWorker


class ProtocolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.worker = InferenceWorker()

    def test_ping_response_keeps_request_id(self) -> None:
        response = handle_line('{"id":"p1","method":"ping","params":{}}', self.worker)
        self.assertTrue(response["ok"])
        self.assertEqual(response["id"], "p1")
        self.assertEqual(response["result"]["status"], "ok")

    def test_invalid_json_uses_stable_error(self) -> None:
        response = handle_line("{broken", self.worker)
        self.assertFalse(response["ok"])
        self.assertEqual(response["error"]["code"], "invalid_request")

    def test_missing_params_is_invalid_request(self) -> None:
        response = handle_line('{"id":2,"method":"ping"}', self.worker)
        self.assertEqual(response["error"]["code"], "invalid_request")

    def test_unknown_method_is_reported(self) -> None:
        response = handle_line('{"id":3,"method":"nope","params":{}}', self.worker)
        self.assertEqual(response["error"]["code"], "method_not_found")

    def test_probe_runs_without_optional_dependencies(self) -> None:
        response = handle_line('{"id":4,"method":"probe","params":{}}', self.worker)
        self.assertTrue(response["ok"])
        self.assertTrue(response["result"]["backends"]["mock"]["available"])

    def test_serve_writes_one_json_object_per_nonempty_line(self) -> None:
        stdin = io.StringIO('\n{"id":1,"method":"ping","params":{}}\n{"id":2,"method":"ping","params":{}}\n')
        stdout = io.StringIO()
        serve(stdin, stdout, self.worker)
        rows = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual([row["id"] for row in rows], [1, 2])


if __name__ == "__main__":
    unittest.main()
