import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from supportiq.api.app import create_app
from supportiq.api.schemas import MAX_CHARACTERS
from supportiq.data.prepare import prepare
from supportiq.ml.bundle import load_bundle
from supportiq.ml.final import Champion
from supportiq.ml.train import train_baselines
from tests.test_ml import KEYWORDS, write_source

SECRET = "collector owe zebra-narrative"


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        root = Path(folder.name)
        write_source(root / "source.csv")
        prepare([root / "source.csv"], root / "data", source="synthetic", retrieved_on="-")
        cls.artifacts, cls.reports = root / "artifacts", root / "reports"
        run = train_baselines(root / "data", cls.artifacts, cls.reports / "runs")[1]
        cls.run_id = run["run_id"]
        cls.bundle = load_bundle(cls.artifacts / cls.run_id)
        frozen = {
            "champion": "M1",
            "candidates": {
                "M1": {
                    "run_id": cls.run_id,
                    "model_sha256": cls.bundle.metadata["model_sha256"],
                }
            },
            "review": {"selected": 0.65},
        }
        (cls.reports / "frozen.json").write_text(json.dumps(frozen), encoding="utf-8")
        client = TestClient(create_app(cls.artifacts, cls.reports))
        cls.client = cls.enterClassContext(client)

    def analyze(self, text: object):
        return self.client.post("/v1/analyze", json={"text": text})

    def test_http_and_offline_predictions_agree(self):
        for text in [*KEYWORDS.values(), "please help me"]:
            response = self.analyze(text)
            self.assertEqual(response.status_code, 200)
            body = response.json()
            offline = self.bundle.predict([text])[0]
            expected = sorted(zip(offline, self.bundle.labels, strict=True), reverse=True)
            self.assertEqual(
                [item["label"] for item in body["top"]], [x[1] for x in expected[:3]]
            )
            for item, (score, _) in zip(body["top"], expected, strict=False):
                self.assertAlmostEqual(item["score"], score, delta=5.1e-5)
            self.assertEqual(body["needs_review"], bool(offline.max() < 0.65))
            self.assertEqual(body["model_version"], self.run_id)

    def test_disabled_modules_are_explicit(self):
        body = self.analyze("card").json()
        for name in ("entity_status", "retrieval_status", "draft_status"):
            self.assertEqual(body[name], "disabled")
        self.assertEqual((body["entities"], body["similar_cases"]), ([], []))
        self.assertIsNone(body["draft"])

    def test_request_ids_are_unique_and_timing_is_reported(self):
        first, second = self.analyze("card"), self.analyze("card")
        self.assertNotEqual(first.json()["request_id"], second.json()["request_id"])
        self.assertEqual(first.headers["X-Request-ID"], first.json()["request_id"])
        self.assertRegex(first.headers["Server-Timing"], r"^app;dur=\d+\.\d$")

    def test_invalid_requests(self):
        self.assertEqual(self.analyze("a" * MAX_CHARACTERS).status_code, 200)
        invalid = ["", "  \n ", "a" * (MAX_CHARACTERS + 1), None, 5]
        for text in invalid:
            with self.subTest(text=str(text)[:10]):
                response = self.analyze(text)
                self.assertEqual(response.status_code, 422)
                self.assertTrue(response.json()["details"])
        for content in (b"not json", b"[]", b'{"other": "x"}'):
            with self.subTest(content=content):
                response = self.client.post(
                    "/v1/analyze",
                    content=content,
                    headers={"content-type": "application/json"},
                )
                self.assertEqual(response.status_code, 422)

    def test_text_never_reaches_logs_or_error_responses(self):
        with self.assertLogs(level="DEBUG") as logs:
            self.analyze(SECRET)
            too_long = self.analyze(SECRET * 1000)
            extra = self.client.post("/v1/analyze", json={"text": "x", "note": SECRET})
            with mock.patch.object(
                type(self.bundle), "predict", side_effect=ValueError(SECRET)
            ):
                failed = self.analyze(SECRET)
        self.assertEqual(
            [r.status_code for r in (too_long, extra, failed)], [422, 422, 500]
        )
        self.assertEqual(failed.headers["X-Request-ID"], failed.json()["request_id"])
        for output in [*logs.output, too_long.text, extra.text, failed.text]:
            self.assertNotIn("zebra", output)

    def test_health(self):
        body = self.client.get("/health").json()
        self.assertEqual((body["status"], body["model_version"]), ("ok", self.run_id))
        self.assertEqual(body["modules"]["retrieval"], "disabled")

    def test_missing_or_changed_model_gives_503(self):
        changed = self.reports.parent / "changed"
        changed.mkdir()
        text = (self.reports / "frozen.json").read_text(encoding="utf-8")
        sha256 = self.bundle.metadata["model_sha256"]
        (changed / "frozen.json").write_text(text.replace(sha256, "0"), encoding="utf-8")
        for reports in (changed, self.reports / "missing"):
            with (
                self.subTest(reports=reports.name),
                self.assertLogs("supportiq.api", "ERROR"),
                TestClient(create_app(self.artifacts, reports)) as client,
            ):
                response = client.post("/v1/analyze", json={"text": "card"})
                self.assertEqual(response.status_code, 503)
                health = client.get("/health")
                self.assertEqual(health.json()["status"], "unavailable")
                self.assertNotIn(str(self.reports.parent), health.text + response.text)

    def test_metrics_empty_state_and_report(self):
        self.assertEqual(self.client.get("/v1/metrics").json()["available"], False)
        path = self.reports / "final_test.json"
        report = {
            "evaluated_on": "test",
            "champion": "M1",
            "review_threshold": 0.65,
            "results": {"M1": {"run_id": self.run_id, "metrics": {"macro_f1": 0.5}}},
        }
        path.write_text(json.dumps(report), encoding="utf-8")
        self.addCleanup(path.unlink)
        body = self.client.get("/v1/metrics").json()
        self.assertEqual((body["available"], body["split"]), (True, "test"))
        self.assertEqual(
            (body["first_date"], body["last_date"]), ("2025-11-01", "2025-12-31")
        )
        self.assertEqual(body["results"]["M1"]["metrics"]["macro_f1"], 0.5)


class WebPageTests(unittest.TestCase):
    def test_page_is_served_only_when_built(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            web = root / "dist"
            missing = TestClient(create_app(root, root, web))
            self.assertEqual(missing.get("/").status_code, 404)
            web.mkdir()
            (web / "index.html").write_text("<p>page</p>", encoding="utf-8")
            client = TestClient(create_app(root, root, web))
            self.assertIn("page", client.get("/").text)
            self.assertFalse(client.get("/v1/metrics").json()["available"])


class ReviewTests(unittest.TestCase):
    def test_review_flag(self):
        champion = Champion(mock.Mock(), 0.65)
        self.assertTrue(champion.needs_review(0.6499))
        self.assertFalse(champion.needs_review(0.65))
        self.assertTrue(Champion(mock.Mock(), None).needs_review(1.0))
