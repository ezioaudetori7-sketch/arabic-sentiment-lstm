"""Run with: python -m unittest discover -s tests"""

import unittest

from src.text import normalize_arabic


class NormalizeArabicTest(unittest.TestCase):
    def test_strips_diacritics_and_tatweel(self):
        self.assertEqual(normalize_arabic("مُحَمَّد"), "محمد")
        self.assertEqual(normalize_arabic("جميـــل"), "جميل")

    def test_unifies_alef_and_alef_maqsura(self):
        self.assertEqual(normalize_arabic("أحمد إبراهيم آدم"), "احمد ابراهيم ادم")
        self.assertEqual(normalize_arabic("على"), "علي")

    def test_drops_urls(self):
        self.assertEqual(
            normalize_arabic("زيارة الموقع https://example.com/x كانت مفيدة"),
            "زيارة الموقع كانت مفيدة",
        )

    def test_keeps_emoji_and_hashtag(self):
        self.assertEqual(normalize_arabic("رائع 😍 #تصميم"), "رائع 😍 #تصميم")

    def test_handles_non_string(self):
        self.assertEqual(normalize_arabic(None), "")


if __name__ == "__main__":
    unittest.main()
