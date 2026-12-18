"""Tests for the agent loop and its limits, using a fake Claude (free, no API calls)."""

import json
import unittest

from agent import loop
from agent.loop import Limits
from agent.tools import TOOL_DEFINITIONS
from tests.helpers import FakeClient, TempDatabase, reply, text, tool_use


class LoopTest(TempDatabase):
    def ask(self, question, client, **options):
        return loop.ask(question, self.db, client=client, allowed_root=self.root, **options)

    def test_runs_tools_then_returns_the_final_answer(self):
        client = FakeClient(
            reply("tool_use", tool_use("t1", "get_schema", {})),
            reply("tool_use", tool_use("t2", "run_sql",
                                       {"query": "SELECT COUNT(*) AS n FROM companies"})),
            reply("end_turn", text("There are 5 companies.")),
        )
        steps = []
        answer = self.ask("How many companies?", client, on_step=steps.append)

        self.assertTrue(answer.finished)
        self.assertEqual(answer.stop_cause, "answered")
        self.assertEqual(answer.text, "There are 5 companies.")
        self.assertEqual([call["tool"] for call in answer.tool_calls], ["get_schema", "run_sql"])
        self.assertEqual((answer.input_tokens, answer.output_tokens), (300, 60))
        self.assertIn("run_sql: SELECT COUNT(*) AS n FROM companies", steps)

        schema_result = client.calls[1]["messages"][-1]["content"][0]
        self.assertEqual(schema_result["tool_use_id"], "t1")
        self.assertIn("CREATE TABLE daily_prices", schema_result["content"])
        sql_result = client.calls[2]["messages"][-1]["content"][0]
        self.assertEqual(json.loads(sql_result["content"])["rows"], [[5]])

    def test_several_tool_calls_are_answered_together_in_one_message(self):
        client = FakeClient(
            reply("tool_use", text("Let me check both."),
                  tool_use("a", "run_sql", {"query": "SELECT 1"}),
                  tool_use("b", "run_sql", {"query": "SELECT 2"})),
            reply("end_turn", text("Done.")),
        )
        self.ask("Two things?", client)
        message = client.calls[1]["messages"][-1]
        self.assertEqual(message["role"], "user")
        self.assertEqual([part["tool_use_id"] for part in message["content"]], ["a", "b"])

    def test_a_refusal_is_reported(self):
        answer = self.ask("Something", FakeClient(reply("refusal")))
        self.assertFalse(answer.finished)
        self.assertEqual(answer.stop_cause, "refusal")

    def test_a_cut_off_reply_is_reported(self):
        answer = self.ask("Something", FakeClient(reply("max_tokens", text("The answer is"))))
        self.assertEqual(answer.stop_cause, "cut_off")
        self.assertIn("cut off", answer.text)

    def test_request_settings(self):
        client = FakeClient(reply("end_turn", text("Hi.")))
        self.ask("Hello", client)
        request = client.calls[0]
        self.assertEqual(request["model"], loop.MODEL)
        self.assertEqual(request["tools"], TOOL_DEFINITIONS)
        self.assertEqual(request["messages"], [{"role": "user", "content": "Hello"}])
        self.assertEqual(request["output_config"], {"effort": loop.EFFORT})
        self.assertEqual(request["fallbacks"], "default")
        self.assertIn("server-side-fallback-2026-07-01", request["betas"])


class LimitsTest(TempDatabase):
    def ask(self, client, **options):
        return loop.ask("Question", self.db, client=client, allowed_root=self.root, **options)

    def test_the_default_limits_match_the_security_brief(self):
        limits = loop.DEFAULT_LIMITS
        self.assertEqual(limits.max_steps, 10)
        self.assertEqual(limits.max_output_tokens_per_call, 2_000)  # brief: 1,000, raised
        self.assertEqual(limits.max_total_tokens, 50_000)
        self.assertEqual(limits.call_timeout_seconds, 60)
        self.assertEqual(limits.max_retries, 2)
        self.assertAlmostEqual(limits.worst_case_cost(), 0.52)

    def test_every_call_carries_the_output_and_time_limits(self):
        client = FakeClient(reply("tool_use", tool_use("t1", "get_schema", {})),
                            reply("end_turn", text("Done.")))
        self.ask(client)
        for request in client.calls:
            self.assertEqual(request["max_tokens"], 2_000)
            self.assertEqual(request["timeout"], 60)

    def test_step_limit(self):
        client = FakeClient(*[reply("tool_use", tool_use(f"t{i}", "get_schema", {}))
                              for i in range(15)])
        answer = self.ask(client)
        self.assertEqual(len(client.calls), 10)
        self.assertEqual(answer.stop_cause, "step_limit")
        self.assertFalse(answer.finished)

    def test_token_limit_stops_before_a_call_that_could_go_over(self):
        client = FakeClient(*[reply("tool_use", tool_use(f"t{i}", "get_schema", {}),
                                    input_tokens=20_000, output_tokens=500) for i in range(10)])
        answer = self.ask(client)
        self.assertEqual(answer.stop_cause, "token_limit")
        self.assertLessEqual(answer.total_tokens, 50_000)
        self.assertEqual(len(client.calls), 2)  # a third call could have passed 50,000

    def test_limits_can_be_tightened(self):
        client = FakeClient(*[reply("tool_use", tool_use(f"t{i}", "get_schema", {}))
                              for i in range(5)])
        answer = self.ask(client, limits=Limits(max_steps=3))
        self.assertEqual(len(client.calls), 3)
        self.assertEqual(answer.stop_cause, "step_limit")

    def test_empty_question_is_refused(self):
        with self.assertRaises(loop.InvalidQuestion):
            loop.ask("   ", self.db, client=FakeClient(), allowed_root=self.root)

    def test_cost_estimate(self):
        answer = loop.Answer(text="", finished=True,
                             input_tokens=1_000_000, output_tokens=1_000_000)
        self.assertAlmostEqual(answer.estimated_cost, 24.0)


if __name__ == "__main__":
    unittest.main()
