import contextlib
import csv
import importlib
import io
import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from supportiq.cli import main
from supportiq.data.prepare import prepare
from supportiq.ml.bundle import BundleError, load_bundle
from supportiq.ml.dataset import DatasetError, load_partition
from supportiq.ml.train import SAMPLE_REQUESTS, train_baselines

KEYWORDS = {
    "Reports": "bureau score inquiry",
    "Debt": "collector owe validation",
    "Account": "checking deposit overdraft",
    "Transfer": "app recipient wallet",
    "Card": "card statement purchase",
}
FILLER = "please help me because this problem was never solved by them".split()


def write_source(path: Path) -> None:
    """Create synthetic complaints whose keywords reveal the label."""
    rng = random.Random(0)
    rows = [["Complaint ID", "Date received", "Consumer complaint narrative", "Product"]]
    months = ["2025-02", "2025-05", "2025-08", "2025-09", "2025-12"]
    for month in months:
        for position, (label, keywords) in enumerate(KEYWORDS.items()):
            for _ in range(20 - 2 * position):
                words = rng.choices(keywords.split(), k=4) + rng.choices(FILLER, k=8)
                rng.shuffle(words)
                text = " ".join(words) + f" {len(rows)}"
                rows.append([str(len(rows)), f"{month}-10", text, label])
    with path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(rows)


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        cls.data = cls.root / "data"
        write_source(cls.root / "source.csv")
        prepare([cls.root / "source.csv"], cls.data, source="synthetic", retrieved_on="-")
        # Training must work without the test set, which proves it is never read.
        (cls.data / "test.jsonl").unlink()
        cls.reports = train_baselines(cls.data, cls.root / "models", cls.root / "runs")
        cls.m0, cls.m1 = cls.reports
        cls.bundle_dir = cls.root / "models" / cls.m1["run_id"]

    def copy_bundle(self, name: str) -> Path:
        target = self.root / name
        target.mkdir()
        for path in self.bundle_dir.iterdir():
            (target / path.name).write_bytes(path.read_bytes())
        return target

    def test_models_behave_as_expected(self):
        self.assertEqual(self.m0["metrics"]["accuracy"], 0.25)
        self.assertEqual(self.m0["metrics"]["macro_f1"], 0.08)
        self.assertGreater(self.m1["metrics"]["macro_f1"], 0.95)
        self.assertTrue(self.m1["converged"])
        self.assertEqual(self.m1["evaluated_on"], "validation")

    def test_reports_contain_no_ids_or_texts(self):
        for path in (self.root / "runs").iterdir():
            content = path.read_text(encoding="utf-8")
            self.assertNotIn("complaint_id", content)
            self.assertNotIn(str(self.root), content)

    def test_reloaded_bundle_reproduces_scores_in_label_order(self):
        bundle = load_bundle(self.bundle_dir)
        self.assertEqual(bundle.labels, list(KEYWORDS))
        scores = bundle.predict(SAMPLE_REQUESTS)
        self.assertEqual(scores.shape, (5, 5))
        np.testing.assert_array_equal(
            scores, load_bundle(self.bundle_dir).predict(SAMPLE_REQUESTS)
        )
        best = bundle.predict(list(KEYWORDS.values())).argmax(axis=1)
        self.assertEqual(best.tolist(), [0, 1, 2, 3, 4])

    def test_raw_input_is_sanitized_before_prediction(self):
        bundle = load_bundle(self.bundle_dir)
        raw, clean = bundle.predict(["card 555-123-4567", "card [PHONE]"])
        np.testing.assert_array_equal(raw, clean)

    def test_damaged_or_incompatible_bundles_are_rejected(self):
        damaged = self.copy_bundle("damaged")
        with (damaged / "model.joblib").open("ab") as handle:
            handle.write(b"x")
        with self.assertRaisesRegex(BundleError, "model_sha256"):
            load_bundle(damaged)

        old = self.copy_bundle("old")
        metadata = json.loads((old / "bundle.json").read_text(encoding="utf-8"))
        metadata["sanitizer_version"] = 0
        (old / "bundle.json").write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaisesRegex(BundleError, "sanitizer_version"):
            load_bundle(old)
        with self.assertRaisesRegex(BundleError, "cannot read"):
            load_bundle(self.root / "missing")

    def test_test_set_is_sealed(self):
        with self.assertRaisesRegex(DatasetError, "sealed"):
            load_partition(self.data, "test")

    def test_modified_data_is_detected(self):
        copy = self.root / "modified"
        copy.mkdir()
        for name in ("manifest.json", "validation.jsonl"):
            text = (self.data / name).read_text(encoding="utf-8")
            (copy / name).write_text(text.replace("please", "kindly"), encoding="utf-8")
        with self.assertRaisesRegex(DatasetError, "modified text"):
            load_partition(copy, "validation")

    def run_cli(self, *arguments: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(arguments)
        return code, out.getvalue(), err.getvalue()

    def test_predict_command(self):
        code, out, _ = self.run_cli(
            "predict", "--bundle", str(self.bundle_dir), "--text", "collector owe"
        )
        result = json.loads(out)
        self.assertEqual(code, 0)
        self.assertEqual(result["model_version"], self.m1["run_id"])
        self.assertEqual(len(result["top"]), 3)
        self.assertEqual(result["top"][0]["label"], "Debt")

        code, _, err = self.run_cli("predict", "--bundle", "missing", "--text", "x")
        self.assertEqual(code, 2)
        self.assertIn("cannot read the bundle", err)

    def test_eda_command_writes_aggregate_report(self):
        # On a new machine, the first import may announce a font cache on stderr. Import it
        # here, so that the check below sees only the command's own output.
        importlib.import_module("matplotlib.font_manager")
        output = self.root / "eda"
        code, _, err = self.run_cli(
            "eda", "--data", str(self.data), "--output", str(output)
        )
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(
            {path.name for path in output.iterdir()},
            {"README.md", "labels.png", "lengths.png", "months.png"},
        )
        report = (output / "README.md").read_text(encoding="utf-8")
        self.assertIn("| Reports |", report)
        self.assertIn("25.0%", report)
