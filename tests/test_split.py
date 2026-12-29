import random
import unittest
from datetime import date

from supportiq.data.split import (
    Candidate,
    SplitError,
    check_split,
    is_earlier,
    make_split,
    partition_for,
    sample,
    select_labels,
)


def candidate(number: int, day: date = date(2025, 1, 1), label: str = "A") -> Candidate:
    return Candidate(str(number), day, label, f"fingerprint-{number}", 0)


class SplitTests(unittest.TestCase):
    def test_boundaries_are_inclusive(self):
        cases = {
            date(2024, 12, 31): None,
            date(2025, 1, 1): "train",
            date(2025, 8, 31): "train",
            date(2025, 9, 1): "validation",
            date(2025, 10, 31): "validation",
            date(2025, 11, 1): "test",
            date(2025, 12, 31): "test",
            date(2026, 1, 1): None,
        }
        for day, expected in cases.items():
            with self.subTest(day=day):
                self.assertEqual(partition_for(day), expected)

    def test_labels_are_the_most_frequent_with_ties_by_name(self):
        rows = [candidate(i, label=x) for i, x in enumerate("GGFFEEDDCCBAAA")]
        self.assertEqual(select_labels(rows), ["A", "C", "D", "E", "F"])

    def test_labels_come_from_training_only(self):
        groups = {
            "train": [candidate(1)],
            "validation": [
                candidate(2, date(2025, 9, 1)),
                candidate(3, date(2025, 9, 1), "New"),
            ],
            "test": [candidate(4, date(2025, 11, 1))],
        }
        labels, split = make_split(groups)
        self.assertEqual(labels, ["A"])
        self.assertEqual([row.complaint_id for row in split["validation"]], ["2"])

    def test_sample_is_independent_of_input_order(self):
        rows = [candidate(i) for i in range(200)]
        shuffled = rows.copy()
        random.Random(0).shuffle(shuffled)
        self.assertEqual(sample(rows, 50), sample(shuffled, 50))
        self.assertNotEqual(sample(rows, 50), rows[:50])

    def test_earlier_compares_date_then_numeric_id(self):
        self.assertTrue(is_earlier(candidate(9), candidate(10)))
        self.assertTrue(is_earlier(candidate(10), candidate(9, date(2025, 1, 2))))

    def test_check_detects_problems(self):
        train = candidate(1)
        validation = candidate(2, date(2025, 9, 1))
        test = candidate(3, date(2025, 11, 1))
        same_text = Candidate("4", date(2025, 11, 1), "A", train.fingerprint, 0)
        same_id = Candidate("1", date(2025, 11, 1), "A", "other", 0)
        check_split({"train": [train], "validation": [validation], "test": [test]})
        for name, bad in {
            "text": [same_text],
            "id": [same_id],
            "dates": [candidate(5)],
            "empty": [],
        }.items():
            with self.subTest(name=name), self.assertRaises(SplitError):
                check_split({"train": [train], "validation": [validation], "test": bad})
