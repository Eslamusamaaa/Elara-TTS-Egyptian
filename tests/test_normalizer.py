"""Tests for the Egyptian text normalizer.  Run:  python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.egyptian_text_normalizer import (  # noqa: E402
    get_plural_form, int_to_egyptian_words, normalize_text_for_tts_egyptian as norm)


class NumberWords(unittest.TestCase):
    def test_teens_hundreds_scales(self):
        self.assertEqual(int_to_egyptian_words(15), "خمستاشر")
        self.assertEqual(int_to_egyptian_words(200), "ميتين")
        self.assertEqual(int_to_egyptian_words(21), "واحد وعشرين")
        self.assertEqual(int_to_egyptian_words(1000), "ألف")
        self.assertEqual(int_to_egyptian_words(2000), "ألفين")
        self.assertEqual(int_to_egyptian_words(3000), "تلاتة آلاف")
        self.assertEqual(int_to_egyptian_words(11000), "حداشر ألف")
        self.assertEqual(int_to_egyptian_words(1_500_000), "مليون وخمسمية ألف")

    def test_counted_noun_rule(self):
        forms = ("جنيه", "جنيهين", "جنيهات")
        self.assertEqual(get_plural_form(1, *forms), "جنيه")
        self.assertEqual(get_plural_form(2, *forms), "جنيهين")
        self.assertEqual(get_plural_form(5, *forms), "جنيهات")
        self.assertEqual(get_plural_form(11, *forms), "جنيه")
        self.assertEqual(get_plural_form(25, *forms), "جنيه")


class Currency(unittest.TestCase):
    def test_pluralisation(self):
        self.assertEqual(norm("2 جنيه"), "اتنين جنيهين")
        self.assertEqual(norm("5 جنيه"), "خمسة جنيهات")
        self.assertEqual(norm("25 جنيه"), "خمسة وعشرين جنيه")
        self.assertEqual(norm("$12.50"), "اتناشر دولار وخمسين سنت")

    def test_currency_letter_needs_word_boundary(self):
        # "5 ج" must not be read as 5 pounds when it starts the word "جامعات"
        self.assertEqual(norm("5 جامعات"), "خمسة جامعات")

    def test_thousands_separator(self):
        self.assertEqual(norm("1,500 جنيه"), "ألف وخمسمية جنيه")


class NumbersDatesTimes(unittest.TestCase):
    def test_thousands_separator_is_not_a_decimal(self):
        self.assertEqual(norm("1,500,000"), "مليون وخمسمية ألف")
        self.assertEqual(norm("1500000"), "مليون وخمسمية ألف")

    def test_decimal(self):
        self.assertEqual(norm("3.5"), "تلاتة نقطة خمسة")

    def test_percent(self):
        self.assertEqual(norm("50%"), "خمسين في المية")

    def test_time(self):
        self.assertEqual(norm("10:45"), "حداشر إلا ربع")
        self.assertEqual(norm("9:30"), "تسعة ونص")

    def test_date(self):
        self.assertEqual(norm("5/3/2024"), "الخامس مارس ألفين وأربعة وعشرين")

    def test_scores_and_ranges_are_not_dates(self):
        self.assertEqual(norm("3-1"), "من تلاتة لحد واحد")
        self.assertEqual(norm("10-15"), "من عشرة لحد خمستاشر")

    def test_phone_number_is_read_digit_by_digit(self):
        self.assertEqual(norm("01012345678"), "صفر واحد صفر واحد اتنين تلاتة أربعة خمسة ستة سبعة تمانية")

    def test_arabic_indic_digits(self):
        self.assertEqual(norm("١٥"), "خمستاشر")

    def test_empty(self):
        self.assertEqual(norm(""), "")
        self.assertEqual(norm("   "), "")

    def test_idempotent_on_plain_text(self):
        text = "السلام عليكم ورحمة الله"
        self.assertEqual(norm(text), text)
        self.assertEqual(norm(norm("عندي 15 جنيه")), norm("عندي 15 جنيه"))


if __name__ == "__main__":
    unittest.main()
