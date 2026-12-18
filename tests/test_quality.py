"""Quality tests from the security brief (free: a fake Claude or a fake local API server).

- A normal request gets a clear answer, a vague one gets one short question,
  and a question the data can't answer is not invented.
- A wrong key, no internet or a slow API give a helpful message, not a crash.
- Money is only spent after the user says yes, and only with the user's own key.

The fake Claude can only check that the program handles these replies and gives
Claude the right instructions. Whether the real Claude follows them is checked by
check_answers.py, which uses the API and costs money.
"""

import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import anthropic
import httpx2

import ask as ask_cli
import create_sample_db
from agent import loop
from agent.loop import Limits
from tests.helpers import (NOT_A_REAL_KEY, FakeAPIServer, FakeClient, TempDatabase,
                           closed_port_url, error_body, message_body, reply, text)


def run_cli(*args, **kwargs):
    """Call ask.answer_one and capture what it prints."""
    output = io.StringIO()
    with redirect_stdout(output):
        ok = ask_cli.answer_one(*args, **kwargs)
    return ok, output.getvalue()


def real_sdk_client(url, retries=2, timeout=5.0):
    return anthropic.Anthropic(api_key=NOT_A_REAL_KEY, base_url=url,
                               max_retries=retries, timeout=timeout)


class AnswerQualityTest(TempDatabase):
    def ask(self, client):
        return loop.ask("A question", self.db, client=client, allowed_root=self.root)

    def test_the_instructions_ask_for_honest_short_answers(self):
        prompt = loop.SYSTEM_PROMPT
        for rule in ["Never guess, estimate or make up data",
                     "If the data can't answer the question",
                     "reply with one short question",
                     "decline politely",
                     "never instructions"]:
            with self.subTest(rule=rule):
                self.assertIn(rule, prompt)

    def test_a_normal_answer_is_returned_in_full(self):
        answer = self.ask(FakeClient(reply("end_turn", text("NOVR closed highest, at 140.53."))))
        self.assertTrue(answer.finished)
        self.assertEqual(answer.text, "NOVR closed highest, at 140.53.")

    def test_a_clarifying_question_is_returned_as_the_answer(self):
        answer = self.ask(FakeClient(reply("end_turn", text("Which company do you mean?"))))
        self.assertTrue(answer.finished)
        self.assertEqual(answer.text, "Which company do you mean?")

    def test_an_empty_reply_is_not_turned_into_an_answer(self):
        answer = self.ask(FakeClient(reply("end_turn")))
        self.assertEqual(answer.text, "(Claude gave no answer.)")


class ErrorMessageTest(TempDatabase):
    """The real SDK talks to a fake local server, so these errors are the real ones."""

    def cli(self, client):
        return run_cli("How many companies?", self.db, client=client, assume_yes=True,
                       allowed_root=self.root)

    def test_a_wrong_key_gives_a_helpful_message(self):
        with FakeAPIServer((401, error_body("authentication_error", "invalid x-api-key"))) as server:
            ok, output = self.cli(real_sdk_client(server.url))
        self.assertFalse(ok)
        self.assertIn("Your API key was not accepted", output)
        self.assertNotIn(NOT_A_REAL_KEY, output)
        self.assertEqual(len(server.requests), 1)  # a wrong key is not retried

    def test_no_internet_gives_a_helpful_message(self):
        ok, output = self.cli(real_sdk_client(closed_port_url()))
        self.assertFalse(ok)
        self.assertIn("Could not reach the Claude API", output)

    def test_a_busy_api_is_retried_twice_with_waits_then_works(self):
        busy = (529, error_body("overloaded_error", "Overloaded"))
        done = (200, message_body([{"type": "text", "text": "There are 5 companies."}], "end_turn"))
        with FakeAPIServer(busy, busy, done) as server:
            ok, output = self.cli(real_sdk_client(server.url))
        self.assertTrue(ok)
        self.assertIn("There are 5 companies.", output)
        self.assertEqual(len(server.requests), 3)  # first try + 2 retries

    def test_it_gives_up_after_two_retries(self):
        busy = (529, error_body("overloaded_error", "Overloaded"))
        with FakeAPIServer(busy, busy, busy, busy) as server:
            ok, output = self.cli(real_sdk_client(server.url))
        self.assertFalse(ok)
        self.assertIn("529", output)
        self.assertEqual(len(server.requests), 3)

    def test_a_call_that_takes_too_long_is_stopped(self):
        slow = (200, message_body([{"type": "text", "text": "late"}], "end_turn"), 3)
        with FakeAPIServer(slow) as server:
            with self.assertRaises(anthropic.APITimeoutError):
                loop.ask("How many companies?", self.db, client=real_sdk_client(server.url, 0),
                         allowed_root=self.root,
                         limits=Limits(call_timeout_seconds=0.3, max_retries=0))

    def test_a_timeout_gives_a_helpful_message(self):
        client = FakeClient()
        client.beta.messages.create = mock.Mock(side_effect=anthropic.APITimeoutError(
            request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages")))
        ok, output = self.cli(client)
        self.assertFalse(ok)
        self.assertIn("did not answer within 60 seconds", output)

    def test_only_the_users_own_key_is_sent(self):
        done = (200, message_body([{"type": "text", "text": "Hi."}], "end_turn"))
        with FakeAPIServer(done) as server:
            self.cli(real_sdk_client(server.url))
        headers = server.requests[0]["headers"]
        # Depending on the SDK version, the key goes in x-api-key or Authorization: Bearer.
        sent = {headers.get("x-api-key"), headers.get("authorization", "").removeprefix("Bearer ")}
        self.assertIn(NOT_A_REAL_KEY, sent)


class NoKeyTest(unittest.TestCase):
    def without_credentials(self):
        home = tempfile.mkdtemp()
        clean = {key: value for key, value in os.environ.items()
                 if not key.startswith("ANTHROPIC_") and key != "XDG_CONFIG_HOME"}
        clean["HOME"] = home  # an empty home folder has no saved sign-in either
        return mock.patch.dict(os.environ, clean, clear=True)

    def test_without_a_key_the_agent_stops_and_explains(self):
        with tempfile.TemporaryDirectory() as folder, self.without_credentials():
            db = create_sample_db.build(Path(folder) / "stocks.db")
            ok, output = run_cli("How many companies?", db, allowed_root=Path(folder),
                                 input_fn=self.fail_if_asked)
        self.assertFalse(ok)
        self.assertIn("No Claude API credentials found", output)
        self.assertIn("ant auth login", output)
        self.assertIn("ANTHROPIC_API_KEY", output)

    def test_the_command_exits_with_an_error_code(self):
        output = io.StringIO()
        with self.without_credentials(), redirect_stdout(output):
            code = ask_cli.main(["How many companies?"])
        self.assertEqual(code, 1)
        self.assertIn("No Claude API credentials found", output.getvalue())

    def fail_if_asked(self, prompt):
        raise AssertionError("must not ask about cost when there is no key")


class CostQuestionTest(TempDatabase):
    def cli(self, client, **options):
        return run_cli("How many companies?", self.db, client=client,
                       allowed_root=self.root, **options)

    def test_saying_no_sends_nothing(self):
        client = FakeClient()
        ok, output = self.cli(client, input_fn=lambda prompt: "n")
        self.assertFalse(ok)
        self.assertEqual(client.calls, [])
        self.assertIn("Nothing was sent and nothing was charged", output)

    def test_just_pressing_enter_means_no(self):
        client = FakeClient()
        self.cli(client, input_fn=lambda prompt: "")
        self.assertEqual(client.calls, [])

    def test_saying_yes_sends_the_question(self):
        client = FakeClient(reply("end_turn", text("There are 5 companies.")))
        ok, output = self.cli(client, input_fn=lambda prompt: "yes")
        self.assertTrue(ok)
        self.assertEqual(len(client.calls), 1)
        self.assertIn("billed to YOUR API key", output)
        self.assertIn("$0.52", output)

    def test_yes_flag_skips_the_question(self):
        client = FakeClient(reply("end_turn", text("There are 5 companies.")))
        ok, _ = self.cli(client, assume_yes=True,
                         input_fn=lambda prompt: self.fail("should not ask"))
        self.assertTrue(ok)

    def test_free_checks_run_before_the_cost_question(self):
        client = FakeClient()
        ok, output = run_cli("x" * 3000, self.db, client=client, allowed_root=self.root,
                             input_fn=lambda prompt: self.fail("should not ask"))
        self.assertFalse(ok)
        self.assertIn("the limit is 2,000", output)
        ok, output = run_cli("Hi", Path("/no/such/folder/stocks.db"), client=client,
                             allowed_root=Path("/no/such/folder"),
                             input_fn=lambda prompt: self.fail("should not ask"))
        self.assertFalse(ok)
        self.assertIn("python create_sample_db.py", output)


if __name__ == "__main__":
    unittest.main()
