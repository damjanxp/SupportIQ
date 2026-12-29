import unittest

from supportiq.data.sanitize import fingerprint, has_content, sanitize


class SanitizeTests(unittest.TestCase):
    def test_replacements(self):
        cases = {
            "Write to jane.doe+x@mail.example.com.": "Write to [EMAIL].",
            "See https://example.com/a?b=1, please": "See [URL], please",
            "SSN 123-45-6789 leaked": "SSN [ID] leaked",
            "Card 4111 1111 1111 1111 used": "Card [ID] used",
            "Account 123456789012 closed": "Account [ID] closed",
            "Ref AB12345678.": "Ref [ID].",
            "Call (555) 123-4567 or 555-123-4567": "Call [PHONE] or [PHONE]",
            "Call +1 555.123.4567 now": "Call [PHONE] now",
            "On XX/XX/XXXX, XXXX XXXX called": "On [REDACTED], [REDACTED] called",
            "In XX/XX/2025 I paid": "In [REDACTED]/2025 I paid",
            "Paid {$1,249.50} twice": "Paid $1,249.50 twice",
            "Paid {$.99} and {$XXXX}.": "Paid $.99 and $[REDACTED].",
            "Paid {$12.50XXXX XXXX today": "Paid $12.50[REDACTED] today",
            "myXXXX accountXXXX XXXXBank": "my[REDACTED] account[REDACTED]Bank",
            "onXX/XX/2025 and XX/XX/XXXXthe": "on[REDACTED]/2025 and [REDACTED]the",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(sanitize(text), expected)

    def test_useful_details_are_preserved(self):
        for text in (
            "I did NOT pay $249, or $12345678.00!",
            "On 2025-01-02 and 12/31/2025 I paid $1,234,567.89.",
            "ZIP 90210, 30 days, 1099 form, Exxon, EXXON, XXL",
        ):
            with self.subTest(text=text):
                self.assertEqual(sanitize(text), text)

    def test_is_idempotent(self):
        once = sanitize("XXXX a@b.com 555-123-4567 12345678 {$5.00} www.example.com")
        self.assertEqual(sanitize(once), once)

    def test_has_content(self):
        self.assertTrue(has_content("[REDACTED] called"))
        self.assertFalse(has_content("[REDACTED] [ID] 123 ..."))


class FingerprintTests(unittest.TestCase):
    def test_ignores_case_whitespace_and_unicode_form(self):
        self.assertEqual(fingerprint("Caf\u00e9  Fee\n"), fingerprint("cafe\u0301 fee"))

    def test_keeps_meaningful_differences(self):
        self.assertNotEqual(fingerprint("I paid"), fingerprint("I paid!"))
