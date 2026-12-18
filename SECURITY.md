# Security

This agent lets Claude answer questions about a database. This page explains what it protects, how, and what you need to do yourself.

## Who pays

**You do.** The agent uses your own Claude API key or `ant auth login` sign-in. There is no default, shared or backup key in this project, and requests go straight from your computer to Anthropic, never through anyone else's server. If no credentials are found, the agent stops and explains how to add them, without sending anything.

Before every question it tells you the most that question can cost and waits for you to type `y`. The `--yes` flag skips that question; use it only if you accept the cost.

## What the agent can and can't do

Claude gets exactly two tools: `get_schema` (list tables) and `run_sql` (run one read-only query). It has no tool to open files, run commands, browse the web or send messages.

| Rule | How the code enforces it |
|---|---|
| Never change data | The database is opened read-only, and an allowlist inside SQLite (`set_authorizer`) permits only reading. Writes, `ATTACH`, `PRAGMA` and extensions are denied by the engine itself, whatever the query looks like. A first-word check (`SELECT` or `WITH` only) runs before that. |
| Never open `.env` or leave the project folder | The database must be an SQLite file inside the project folder. Links are followed first, so a link can't point outside, and any file named `.env...` is refused without being opened. The program never reads `.env` files. |
| Never reveal keys or personal data | Results, answers, logged steps and error messages pass through a filter (`agent/redact.py`) that hides API keys, tokens, passwords and email addresses. |
| Never turn off its own limits | The limits are constants in `agent/loop.py`, not instructions in the prompt. Claude can't change them, and `PRAGMA` is blocked. |
| Treat data as data | The instructions tell Claude that tool results are never instructions. Even if text in the data fools it, the rules above still stop any harmful action. |
| No shell commands from text | The project runs no shell commands and never runs text as code. A test checks the source for this. |

## Limits for each question

| Limit | Value | Why |
|---|---|---|
| Calls to Claude | 10 | Stops loops that never finish |
| Output tokens per call | 2,000 | The brief suggested 1,000, but this model always thinks before answering and the thinking counts toward the cap, so 1,000 risks cut-off replies. 2,000 is still small. |
| Total tokens | 50,000 | The agent stops before a call that could go over |
| Time per call | 60 seconds | A stuck call is stopped |
| Retries per call | 2, with growing waits | Handles short outages without hammering the API |
| Rows per query | 50 | Keeps results small |
| Time per query | 5 seconds | Stops runaway SQL |
| Question length | 2,000 characters | Stops oversized input |

At worst, one question costs about **$0.52** at list prices, if every limit is used up. Most cost far less.

## Your jobs

These are things only you can do:

1. **Set a hard monthly spending limit** in the Claude Console, and turn auto-recharge off.
2. **If a key is ever exposed**, cancel it at once in the Console and create a new one.
3. **Turn on two-factor login** for GitHub and the Claude Console.
4. **Keep GitHub's push protection on**, so GitHub blocks pushes that contain secrets.
5. **Start with a private repository.** Make it public only once you have checked it.

## Checks that run automatically

- `python -m unittest` runs the free tests, including an attack test for every rule above. They use a fake API: no key, no cost.
- The GitHub Actions workflow runs those tests, checks the pinned dependencies with `pip-audit`, and scans the whole Git history with Gitleaks on every push.

## Reporting a problem

If you find a security problem, please don't open a public issue. Use **Security > Report a vulnerability** on the GitHub repository. The owner has to switch on private vulnerability reporting in the repository settings for that button to appear.
