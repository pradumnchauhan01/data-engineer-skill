"""Tests for the sample database and the agent's tools (free, no API calls)."""

import json
import time
import unittest

import create_sample_db
from agent import tools
from tests.helpers import TempDatabase, read_all


class SampleDatabaseTest(TempDatabase):
    def test_five_companies_with_a_row_for_every_weekday(self):
        weekdays = len(create_sample_db.trading_days(2025))
        self.assertEqual(weekdays, 261)
        self.assertEqual(self.count_prices(), 5 * weekdays)

    def test_building_again_gives_exactly_the_same_data(self):
        other = create_sample_db.build(self.root / "again.db")
        query = "SELECT * FROM daily_prices ORDER BY ticker, trade_date"
        self.assertEqual(self.query(query), read_all(other, query))

    def test_running_twice_replaces_instead_of_duplicating(self):
        before = self.count_prices()
        create_sample_db.build(self.db)
        self.assertEqual(self.count_prices(), before)
        self.assertFalse(self.db.with_name("stocks.db.tmp").exists())

    def test_prices_make_sense(self):
        bad = self.query(
            "SELECT COUNT(*) FROM daily_prices WHERE NOT ("
            "low > 0 AND low <= open AND open <= high AND low <= close AND close <= high "
            "AND volume > 0)")[0][0]
        self.assertEqual(bad, 0)


class CheckQueryTest(unittest.TestCase):
    def test_allows_select_and_with(self):
        self.assertEqual(tools.check_query("SELECT 1"), "SELECT 1")
        self.assertEqual(tools.check_query("  select 1;  "), "select 1")
        self.assertEqual(tools.check_query("WITH x AS (SELECT 1) SELECT * FROM x"),
                         "WITH x AS (SELECT 1) SELECT * FROM x")

    def test_rejects_two_statements_and_empty_queries(self):
        with self.assertRaises(tools.QueryRejected):
            tools.check_query("SELECT 1; DROP TABLE companies")
        with self.assertRaises(tools.QueryRejected):
            tools.check_query("   ;  ")


class RunSqlTest(TempDatabase):
    def setUp(self):
        super().setUp()
        self.conn = tools.connect_read_only(self.db, allowed_root=self.root)

    def tearDown(self):
        self.conn.close()
        super().tearDown()

    def test_returns_columns_and_rows(self):
        result = tools.run_sql(self.conn, "SELECT ticker FROM companies ORDER BY ticker")
        self.assertEqual(result["columns"], ["ticker"])
        self.assertEqual(result["rows"], [["GRFD"], ["HLXP"], ["HRBK"], ["NOVR"], ["QBTS"]])
        self.assertFalse(result["truncated"])

    def test_joins_ctes_and_window_functions_work(self):
        result = tools.run_sql(self.conn, """
            WITH ranked AS (
                SELECT p.ticker, c.sector, p.close,
                       RANK() OVER (PARTITION BY p.ticker ORDER BY p.close DESC) AS r
                FROM daily_prices p JOIN companies c USING (ticker))
            SELECT ticker, sector FROM ranked WHERE r = 1 ORDER BY ticker""")
        self.assertEqual(result["row_count"], 5)

    def test_cuts_off_big_results(self):
        result = tools.run_sql(self.conn, "SELECT * FROM daily_prices", max_rows=10)
        self.assertEqual(result["row_count"], 10)
        self.assertTrue(result["truncated"])

    def test_stops_a_query_that_never_ends(self):
        endless = ("WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) "
                   "SELECT COUNT(*) FROM n")
        start = time.monotonic()
        with self.assertRaises(tools.QueryRejected):
            tools.run_sql(self.conn, endless, time_limit=0.2)
        self.assertLess(time.monotonic() - start, 3)


class DatabasePathTest(TempDatabase):
    def test_missing_database_is_reported_and_not_created(self):
        missing = self.root / "missing.db"
        with self.assertRaises(FileNotFoundError):
            tools.connect_read_only(missing, allowed_root=self.root)
        self.assertFalse(missing.exists())

    def test_a_file_that_is_not_sqlite_is_refused(self):
        fake = self.root / "notes.db"
        fake.write_text("just some text")
        with self.assertRaises(tools.UnsafeDatabasePath):
            tools.connect_read_only(fake, allowed_root=self.root)


class RunToolTest(TempDatabase):
    def setUp(self):
        super().setUp()
        self.conn = tools.connect_read_only(self.db, allowed_root=self.root)

    def tearDown(self):
        self.conn.close()
        super().tearDown()

    def test_get_schema_lists_tables_and_row_counts(self):
        text, is_error = tools.run_tool(self.conn, "get_schema", {})
        self.assertFalse(is_error)
        self.assertIn("CREATE TABLE companies", text)
        self.assertIn("CREATE TABLE daily_prices", text)
        self.assertIn("-- daily_prices has 1305 rows", text)

    def test_run_sql_returns_json(self):
        text, is_error = tools.run_tool(
            self.conn, "run_sql", {"query": "SELECT COUNT(*) AS n FROM companies"})
        self.assertFalse(is_error)
        self.assertEqual(json.loads(text)["rows"], [[5]])

    def test_problems_come_back_as_errors_instead_of_crashing(self):
        cases = [
            ("run_sql", {"query": "DROP TABLE companies"}, "Query rejected"),
            ("run_sql", {"query": "SELECT no_such_column FROM companies"}, "SQLite error"),
            ("delete_everything", {}, "Unknown tool"),
        ]
        for name, tool_input, message in cases:
            with self.subTest(name=name, tool_input=tool_input):
                text, is_error = tools.run_tool(self.conn, name, tool_input)
                self.assertTrue(is_error)
                self.assertIn(message, text)


if __name__ == "__main__":
    unittest.main()
