import json
import tempfile
import unittest
from pathlib import Path

from supportiq.data.prepare import prepare
from supportiq.ml.final import FreezeError, freeze, run_final_test
from supportiq.ml.train import train_baselines, train_semantic
from tests.test_embeddings import StubEncoder
from tests.test_ml import write_source


class FinalTestTests(unittest.TestCase):
    """Runs the whole protocol on synthetic data with a stub encoder."""

    def test_freeze_then_one_final_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, models, reports = root / "data", root / "models", root / "reports"
            cache = root / "cache"
            write_source(root / "source.csv")
            prepare([root / "source.csv"], data, source="synthetic", retrieved_on="-")
            places = (data, models, reports, cache)
            runs = train_baselines(data, models, reports)
            runs += train_semantic(data, models, reports, cache, StubEncoder())
            ids = [run["run_id"] for run in runs]

            with self.assertRaisesRegex(FreezeError, "run the freeze command"):
                run_final_test(*places, StubEncoder())
            with self.assertRaisesRegex(FreezeError, "exactly one run"):
                freeze(ids[:3], *places, StubEncoder())

            hidden = root / "hidden.jsonl"
            (data / "test.jsonl").rename(hidden)  # Freezing must not need the test set.
            frozen = freeze(ids, *places, StubEncoder())
            hidden.rename(data / "test.jsonl")
            self.assertIn(frozen["champion"], ("M1", "M2", "M3"))

            report = run_final_test(*places, StubEncoder())
            self.assertEqual(set(report["results"]), {"M0", "M1", "M2", "M3"})
            self.assertEqual(report["results"]["M1"]["metrics"]["rows"], 80)
            self.assertNotIn("complaint_id", json.dumps(report))
            with self.assertRaisesRegex(FreezeError, "only once"):
                run_final_test(*places, StubEncoder())
            with self.assertRaisesRegex(FreezeError, "no longer change"):
                freeze(ids, *places, StubEncoder())
