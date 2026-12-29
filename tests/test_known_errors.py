"""Known mistakes of the frozen champion, reproduced with synthetic paraphrases.

These tests document limitations found in the error review (docs/experiments.md). If one
fails after a model change, the behavior changed: check whether the mistake is fixed.
They need the local champion bundle and are skipped where it does not exist.
"""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).parent.parent
FROZEN = ROOT / "reports" / "frozen.json"

REPORTS = "Credit reporting or other personal consumer reports"
BANK = "Checking or savings account"


def champion_directory() -> Path | None:
    if not FROZEN.is_file():
        return None
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    run_id = frozen["candidates"][frozen["champion"]]["run_id"]
    directory = ROOT / "artifacts" / run_id
    return directory if directory.is_dir() else None


@unittest.skipIf(champion_directory() is None, "the champion bundle is not available")
class KnownErrorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from supportiq.ml.bundle import load_bundle

        cls.bundle = load_bundle(champion_directory())

    def predict(self, text: str) -> tuple[str, float]:
        scores = self.bundle.predict([text])[0]
        return self.bundle.labels[scores.argmax()], float(scores.max())

    def test_card_complaint_that_never_mentions_a_card(self):
        """Consumers filed similar texts under Credit card."""
        label, _ = self.predict(
            "Late payment entries on my credit report are inaccurate. I request that "
            "these entries be verified, and corrected or removed if that is not possible."
        )
        self.assertEqual(label, REPORTS)

    def test_scam_through_a_payment_app_with_bank_like_accounts(self):
        """Consumers filed similar texts under Money transfer. The score is very high."""
        label, score = self.predict(
            "Someone pretending to be my banking app called me and I gave them my "
            "details. They emptied my account and the bank denied my claim."
        )
        self.assertEqual(label, BANK)
        self.assertGreater(score, 0.9)
