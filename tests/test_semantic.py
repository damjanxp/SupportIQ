import tempfile
import unittest
from pathlib import Path

import numpy as np

from supportiq.data.prepare import prepare
from supportiq.ml.bundle import BundleError, load_bundle
from supportiq.ml.train import train_semantic
from tests.test_embeddings import StubEncoder
from tests.test_ml import KEYWORDS, write_source


class SemanticTrainingTests(unittest.TestCase):
    """Uses a stub encoder, so scores here say nothing about real model quality."""

    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        write_source(cls.root / "source.csv")
        prepare(
            [cls.root / "source.csv"],
            cls.root / "data",
            source="synthetic",
            retrieved_on="-",
        )
        (cls.root / "data" / "test.jsonl").unlink()
        cls.m2, cls.m3 = train_semantic(
            cls.root / "data",
            cls.root / "models",
            cls.root / "runs",
            cls.root / "cache",
            StubEncoder(),
        )

    def test_reports(self):
        self.assertEqual((self.m2["input_columns"], self.m3["input_columns"]), (384, 390))
        self.assertEqual(self.m2["config"], self.m3["config"])
        # Every synthetic text has 13 words, above the stub limit of 8 tokens.
        self.assertEqual(self.m2["truncated_share"], {"train": 1.0, "validation": 1.0})
        self.assertGreater(self.m2["metrics"]["macro_f1"], 0.8)

    def test_bundles_keep_the_label_order(self):
        for report in (self.m2, self.m3):
            bundle = load_bundle(self.root / "models" / report["run_id"], StubEncoder())
            scores = bundle.predict([f"{words} {words}" for words in KEYWORDS.values()])
            with self.subTest(model=report["model"]):
                self.assertEqual(bundle.labels, list(KEYWORDS))
                self.assertEqual(scores.argmax(axis=1).tolist(), [0, 1, 2, 3, 4])
                np.testing.assert_allclose(scores.sum(axis=1), 1, atol=1e-5)

    def test_selected_setting_is_used_and_survives_reload(self):
        setting = {"n_estimators": 20, "class_weight": "balanced", "windows": 2}
        places = (self.root / name for name in ("data", "models2", "runs2", "cache"))
        report = train_semantic(*places, StubEncoder(), setting)[0]
        self.assertEqual(report["config"]["n_estimators"], 20)
        self.assertEqual(report["config"]["class_weight"], "balanced")
        bundle = load_bundle(self.root / "models2" / report["run_id"], StubEncoder())
        self.assertEqual(bundle.windows, 2)

    def test_another_encoder_revision_is_rejected(self):
        encoder = StubEncoder()
        encoder.revision = "other"
        with self.assertRaisesRegex(BundleError, "encoder is"):
            load_bundle(self.root / "models" / self.m2["run_id"], encoder)
