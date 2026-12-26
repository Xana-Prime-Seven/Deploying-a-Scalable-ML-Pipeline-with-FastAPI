"""HTTP endpoint tests using FastAPI's real application routes."""

import unittest

from fastapi.testclient import TestClient

from local_api import data
from main import app


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()

    def test_root_greeting(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Welcome", response.json()["message"])

    def test_inference_both_classes(self):
        """Use representative records to check both returned income labels."""
        high = dict(data, age=52, education="Doctorate", occupation="Exec-managerial")
        high.update({"education-num": 16, "capital-gain": 15024})
        low = dict(data, age=21, education="HS-grad", occupation="Other-service")
        low.update({
            "education-num": 9, "marital-status": "Never-married",
            "relationship": "Own-child", "hours-per-week": 20,
        })
        for payload, expected in [(high, ">50K"), (low, "<=50K")]:
            with self.subTest(expected=expected):
                response = self.client.post("/data/", json=payload)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), {"result": expected})

    def test_missing_input_is_rejected(self):
        response = self.client.post("/data/", json={"age": 37})
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
