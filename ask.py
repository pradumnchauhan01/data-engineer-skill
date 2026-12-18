"""Ask the agent a question about the database.

    python ask.py "Which company had the highest closing price in March 2025?"
    python ask.py            (no question: type questions one by one, empty line to quit)
    python ask.py --yes ...  (skip the "this costs money" question)

Each question is sent to Claude with YOUR OWN API key, so you pay for it.
The program asks before every question.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable

import anthropic

from agent.loop import (DEFAULT_LIMITS, InvalidQuestion, MissingCredentials, ask,
                        check_question, has_credentials, make_client)
from agent.redact import redact
from agent.tools import PROJECT_ROOT, UnsafeDatabasePath, check_database_path

DEFAULT_DB = PROJECT_ROOT / "data" / "stocks.db"

NO_CREDENTIALS_HELP = """No Claude API credentials found, so nothing was sent and nothing was charged.

This agent uses YOUR OWN API key, and you pay for what you use. To add one:
  * Sign in:  ant auth login
  * Or create a key at https://platform.claude.com/keys/api-keys and run
        export ANTHROPIC_API_KEY="your-key"
    in the same terminal (see .env.example).
Set a monthly spending limit in the Claude Console before you start."""


def confirm_cost(input_fn: Callable[[str], str] = input) -> bool:
    """Ask before spending money. Anything but 'y' or 'yes' means no."""
    print(f"This question will be sent to Claude and billed to YOUR API key "
          f"(at most about ${DEFAULT_LIMITS.worst_case_cost():.2f}).")
    try:
        reply = input_fn("Continue? [y/N] ")
    except (EOFError, KeyboardInterrupt):
        return False
    return reply.strip().lower() in ("y", "yes")


def answer_one(question: str, db: Path, client=None, assume_yes: bool = False,
               input_fn: Callable[[str], str] = input,
               allowed_root: Path = PROJECT_ROOT) -> bool:
    """Check everything, ask before spending, then ask the agent. False on any problem."""
    try:  # free checks first: nothing is sent if these fail
        question = check_question(question)
        check_database_path(db, allowed_root)
    except (InvalidQuestion, UnsafeDatabasePath, FileNotFoundError) as error:
        print(error)
        return False

    if client is None:
        client = make_client()
        if not has_credentials(client):
            print(NO_CREDENTIALS_HELP)
            return False

    if not assume_yes and not confirm_cost(input_fn):
        print("Cancelled. Nothing was sent and nothing was charged.")
        return False

    print(f"\nQuestion: {question}")
    try:
        answer = ask(question, db, client=client, allowed_root=allowed_root,
                     on_step=lambda step: print(f"  [agent] {step}"))
    except MissingCredentials:
        print(NO_CREDENTIALS_HELP)
        return False
    except anthropic.AuthenticationError:
        print("Your API key was not accepted: it may be mistyped, cancelled or expired. "
              "Check ANTHROPIC_API_KEY, or sign in again with `ant auth login`.")
        return False
    except anthropic.PermissionDeniedError as error:
        print(redact(f"Your key is not allowed to do this: {error.message}"))
        return False
    except anthropic.RateLimitError:
        print(f"Rate limited, even after {DEFAULT_LIMITS.max_retries} retries. "
              "Wait a minute and try again.")
        return False
    except anthropic.APIStatusError as error:
        print(redact(f"The Claude API returned an error ({error.status_code}): {error.message}"))
        return False
    except anthropic.APITimeoutError:
        print(f"Claude did not answer within {DEFAULT_LIMITS.call_timeout_seconds:g} seconds, "
              f"even after {DEFAULT_LIMITS.max_retries} retries. Try again later.")
        return False
    except anthropic.APIConnectionError:
        print(f"Could not reach the Claude API, even after {DEFAULT_LIMITS.max_retries} retries. "
              "Check your internet connection.")
        return False
    except TypeError as error:  # the SDK's own "no credentials" error, just in case
        if "authentication" not in str(error).lower():
            raise
        print(NO_CREDENTIALS_HELP)
        return False

    print(f"\nAnswer: {answer.text}")
    print(f"  ({len(answer.tool_calls)} tool calls, "
          f"{answer.input_tokens:,} input + {answer.output_tokens:,} output tokens, "
          f"about ${answer.estimated_cost:.3f})")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask questions about the stock-prices database.")
    parser.add_argument("question", nargs="?", help="your question; leave out to type several")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB,
                        help="SQLite database inside the project folder")
    parser.add_argument("--yes", action="store_true",
                        help="don't ask before each paid question")
    args = parser.parse_args(argv)

    client = make_client()
    if not has_credentials(client):
        print(NO_CREDENTIALS_HELP)
        return 1

    if args.question:
        return 0 if answer_one(args.question, args.db, client, args.yes) else 1

    print("Ask about the stock-prices database. Press Enter on an empty line to quit.")
    print("Each question is answered on its own: the agent does not remember earlier ones.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            return 0
        answer_one(question, args.db, client, args.yes)


if __name__ == "__main__":
    sys.exit(main())
