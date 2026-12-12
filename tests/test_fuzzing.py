
import json
import math
import os
import random
import copy
import unittest
import urllib.request
import urllib.error


BASE_URL = os.getenv(
    "BASE_URL", "http://localhost:8080"
)

MODEL_URL = "/v2/models/mnist"
INFER_URL = MODEL_URL + "/infer"

random.seed(42)


def request(path, payload=None):
    data = (
        json.dumps(payload).encode()
        if payload is not None
        else None
    )

    req = urllib.request.Request(
        BASE_URL + path,
        data=data,
        headers={"Content-Type": "application/json"}
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read()
            return resp.status, json.loads(body) if body else {}

    except urllib.error.HTTPError as error:
        body = error.read()

        try:
            result = json.loads(body)
        except ValueError:
            result = body.decode(errors="replace")

        return error.code, result


class TestInference(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        status, metadata = request(MODEL_URL)

        assert status == 200

        cls.input_info = metadata["inputs"][0]
        cls.output_info = metadata["outputs"][0]
        cls.size = math.prod(cls.input_info["shape"])

    def make_payload(self, data=None):
        return {
            "id": "test-001",
            "inputs": [
                {
                    "name": self.input_info["name"],
                    "datatype": self.input_info["datatype"],
                    "shape": self.input_info["shape"],
                    "data": (
                        [0.0] * self.size
                        if data is None else data
                    )
                }
            ]
        }

    def check_success(self, payload, path=INFER_URL):
        status, result = request(path, payload)

        self.assertEqual(status, 200, result)
        self.assertEqual(result["model_name"], "mnist")
        self.assertEqual(result["model_version"], "1")

        if "id" in payload:
            self.assertEqual(result["id"], payload["id"])

        self.assertEqual(len(result["outputs"]), 1)

        output = result["outputs"][0]

        for field in ("name", "datatype", "shape"):
            self.assertEqual(
                output[field], self.output_info[field]
            )

        self.assertEqual(
            len(output["data"]),
            math.prod(output["shape"])
        )

        self.assertTrue(
            all(math.isfinite(x) for x in output["data"])
        )

    def check_error(self, payload, expected=400, path=INFER_URL):
        status, result = request(path, payload)

        self.assertEqual(status, expected, result)
        self.assertIsInstance(result, dict)
        self.assertIn("error", result)
        self.assertIsInstance(result["error"], str)

    def test_health(self):
        paths = [
            "/v2/health/live",
            "/v2/health/ready",
            MODEL_URL + "/ready",
            MODEL_URL + "/versions/1/ready"
        ]

        for path in paths:
            with self.subTest(path=path):
                status, _ = request(path)
                self.assertEqual(status, 200)

    def test_metadata(self):
        status, result = request("/v2")
        self.assertEqual(status, 200)
        self.assertIn("name", result)
        self.assertIn("version", result)
        self.assertIn("extensions", result)

    def test_zeros(self):
        self.check_success(self.make_payload())

    def test_ones(self):
        self.check_success(
            self.make_payload([1.0] * self.size)
        )

    def test_negative_values(self):
        self.check_success(
            self.make_payload([-1.0] * self.size)
        )

    def test_nested_data(self):
        data = [[[[0.0] * 28 for _ in range(28)]]]
        self.check_success(self.make_payload(data))

    def test_no_id(self):
        payload = self.make_payload()
        del payload["id"]
        self.check_success(payload)

    def test_versioned_inference(self):
        self.check_success(
            self.make_payload(),
            MODEL_URL + "/versions/1/infer"
        )

    def test_requested_output(self):
        payload = self.make_payload()
        payload["outputs"] = [
            {"name": self.output_info["name"]}
        ]
        self.check_success(payload)

    def test_random_inputs(self):
        for i in range(50):
            with self.subTest(iteration=i):
                data = [
                    random.uniform(-100, 100)
                    for _ in range(self.size)
                ]
                self.check_success(self.make_payload(data))

    def test_invalid_data(self):
        cases = {
            "empty": [],
            "too_short": [0.0] * (self.size - 1),
            "too_long": [0.0] * (self.size + 1),
            "strings": ["hello"] * self.size,
            "booleans": [True] * self.size,
            "nulls": [None] * self.size,
            "nan": [float("nan")] * self.size,
            "infinity": [float("inf")] * self.size,
            "overflow": [1e100] * self.size,
            "ragged": [[1, 2], [3]]
        }

        for name, data in cases.items():
            with self.subTest(case=name):
                self.check_error(self.make_payload(data))

    def test_invalid_tensor_fields(self):
        cases = [
            ("name", "wrong_input"),
            ("datatype", "INT64"),
            ("shape", [1, 784]),
            ("shape", [1, 1, -28, 28]),
            ("shape", [1, 1, 28.0, 28]),
            ("shape", None)
        ]

        for field, value in cases:
            with self.subTest(field=field, value=value):
                payload = self.make_payload()
                payload["inputs"][0][field] = value
                self.check_error(payload)

    def test_missing_fields(self):
        self.check_error({})
        self.check_error({"inputs": []})
        self.check_error({"inputs": None})

        for field in ("name", "datatype", "shape", "data"):
            with self.subTest(field=field):
                payload = self.make_payload()
                del payload["inputs"][0][field]
                self.check_error(payload)

    def test_unknown_model(self):
        self.check_error(
            self.make_payload(),
            expected=404,
            path="/v2/models/unknown/infer"
        )

    def test_unknown_version(self):
        self.check_error(
            self.make_payload(),
            expected=404,
            path=MODEL_URL + "/versions/999/infer"
        )

    def test_random_mutations(self):
        for i in range(100):
            with self.subTest(iteration=i):
                payload = copy.deepcopy(self.make_payload())

                index = random.randrange(self.size)
                payload["inputs"][0]["data"][index] = (
                    random.choice([
                        None, True, "bad", {}, [], 1e100
                    ])
                )

                self.check_error(payload)

    def test_server_survives_errors(self):
        for _ in range(10):
            self.check_error({})

        self.check_success(self.make_payload())

        status, _ = request("/v2/health/live")
        self.assertEqual(status, 200)


    def test_invalid_parameters(self):
        invalid_values = [
            None,
            [],
            42,
            "bad",
            {"x": []},
            {"x": {}},
            {"x": None},
            {"x": float("nan")},
            {"x": float("inf")},
        ]

        for location in ("request", "input", "output"):
            for value in invalid_values:
                with self.subTest(location=location, value=value):
                    payload = self.make_payload()

                    if location == "request":
                        target = payload
                    elif location == "input":
                        target = payload["inputs"][0]
                    else:
                        payload["outputs"] = [
                            {"name": self.output_info["name"]}
                        ]
                        target = payload["outputs"][0]

                    target["parameters"] = value
                    self.check_error(payload)

    def test_valid_parameters(self):
        valid_values = [
            {},
            {
                "text": "test",
                "integer": 1,
                "number": 0.5,
                "flag": True,
            },
        ]

        for location in ("request", "input", "output"):
            for value in valid_values:
                with self.subTest(location=location, value=value):
                    payload = self.make_payload()

                    if location == "request":
                        target = payload
                    elif location == "input":
                        target = payload["inputs"][0]
                    else:
                        payload["outputs"] = [
                            {"name": self.output_info["name"]}
                        ]
                        target = payload["outputs"][0]

                    target["parameters"] = value
                    self.check_success(payload)

    def test_invalid_utf8_error_format(self):
        req = urllib.request.Request(
            BASE_URL + INFER_URL,
            data=b"\xff",
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                self.fail(
                    f"Expected HTTP 400, received {response.status}"
                )
        except urllib.error.HTTPError as error:
            self.assertEqual(error.code, 400)

            result = json.loads(error.read())

            self.assertIsInstance(result, dict)
            self.assertIn("error", result)
            self.assertIsInstance(result["error"], str)
            self.assertNotIn("detail", result)

if __name__ == "__main__":
    unittest.main(verbosity=2)
