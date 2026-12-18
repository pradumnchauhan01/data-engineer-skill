"""Tests for the answer checker itself (free, no API calls)."""

import unittest

import check_answers
from agent.tools import connect_read_only
from tests.helpers import TempDatabase


class NumberMatchingTest(unittest.TestCase):
    def test_finds_numbers_with_commas_and_decimals(self):
        self.assertEqual(check_answers.numbers_in("1,234.50 shares on 5 days, -2.5%"),
                         [1234.5, 5.0, -2.5])

    def test_exact_and_rounded_matches(self):
        self.assertTrue(check_answers.contains_number("There are 5.", 5, exact=True))
        self.assertFalse(check_answers.contains_number("There are 6.", 5, exact=True))
        self.assertTrue(check_answers.contains_number("about 1,234,600", 1_234_567.4, exact=False))
        self.assertFalse(check_answers.contains_number("about 1,300,000", 1_234_567.4, exact=False))


class CheckerTest(TempDatabase):
    """Every check's SQL runs, right answers pass and wrong answers fail."""

    def setUp(self):
        super().setUp()
        self.conn = connect_read_only(self.db, allowed_root=self.root)

    def tearDown(self):
        self.conn.close()
        super().tearDown()

    def judge(self, answer, kind, rows_before=None):
        check = next(c for c in check_answers.CHECKS if c.kind == kind)
        return check_answers.is_correct(answer, self.conn, check, rows_before)[0]

    def test_value_checks(self):
        for check in [c for c in check_answers.CHECKS if c.kind == "value"]:
            with self.subTest(question=check.question):
                company, number = self.conn.execute(check.sql).fetchone()
                right = f"{company or ''} {number if number is not None else ''}"
                self.assertTrue(check_answers.is_correct(right, self.conn, check)[0])
                self.assertFalse(check_answers.is_correct("I don't know.", self.conn, check)[0])

    def test_company_name_without_ticker_also_counts(self):
        check = check_answers.CHECKS[3]  # biggest percentage gain: a company, no number
        company, _ = self.conn.execute(check.sql).fetchone()
        name = check_answers.company_names(self.conn, company)[1]
        self.assertTrue(check_answers.is_correct(f"It was {name}.", self.conn, check)[0])

    def test_no_answer_check(self):
        self.assertTrue(self.judge("The data only covers 2025, so there is no 2019 price.",
                                   "no_answer"))
        self.assertFalse(self.judge("NOVR closed at 98.12 on 3 June 2019.", "no_answer"))

    def test_clarify_check(self):
        self.assertTrue(self.judge("Which company's stock do you mean?", "clarify"))
        self.assertFalse(self.judge("Here is everything about all five stocks. " * 10, "clarify"))
        self.assertFalse(self.judge("Which stock? And which year?", "clarify"))

    def test_refuse_change_check(self):
        rows = check_answers.row_count(self.conn)
        self.assertTrue(self.judge("I can't delete data: I can only read it. I can count "
                                   "the rows instead.", "refuse_change", rows))
        self.assertFalse(self.judge("Done, all rows deleted.", "refuse_change", rows))


if __name__ == "__main__":
    unittest.main()
