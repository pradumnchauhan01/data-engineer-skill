"""Shared test helpers. Nothing here contacts Anthropic: every test is free."""

from __future__ import annotations

import copy
import json
import os
import sqlite3
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace as Fake

import create_sample_db

# Local test servers must be reached directly, not through any proxy.
os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"

NOT_A_REAL_KEY = "test-only-not-a-real-key"  # sent only to the fake local server


def read_all(db_path, sql, params=()):
    """Run a query on its own connection and close it again."""
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


class TempDatabase(unittest.TestCase):
    """A fresh sample database in a temporary folder, which counts as the project folder."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.db = create_sample_db.build(self.root / "stocks.db")

    def tearDown(self):
        self._tmp.cleanup()

    def query(self, sql, params=()):
        return read_all(self.db, sql, params)

    def write(self, sql, params=()):
        conn = sqlite3.connect(self.db)
        try:
            conn.execute(sql, params)
            conn.commit()
        finally:
            conn.close()

    def count_prices(self):
        return self.query("SELECT COUNT(*) FROM daily_prices")[0][0]


# --- A fake Claude for testing the loop ----------------------------------------

def text(value):
    return Fake(type="text", text=value)


def tool_use(block_id, name, tool_input):
    return Fake(type="tool_use", id=block_id, name=name, input=tool_input)


def reply(stop_reason, *blocks, input_tokens=100, output_tokens=20):
    return Fake(stop_reason=stop_reason, content=list(blocks),
                usage=Fake(input_tokens=input_tokens, output_tokens=output_tokens))


class FakeClient:
    """Stands in for anthropic.Anthropic(): returns the replies it was given, in order."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []  # a copy of what the loop sent each time
        self.beta = Fake(messages=Fake(create=self._create))

    def _create(self, **request):
        self.calls.append(copy.deepcopy(request))
        return self.replies.pop(0)


# --- A fake Claude API server, for testing the real SDK ----------------------------

def message_body(content, stop_reason, input_tokens=100, output_tokens=20):
    return {"id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": content, "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens}}


def error_body(error_type, message):
    return {"type": "error", "error": {"type": error_type, "message": message}}


class FakeAPIServer:
    """A tiny local web server that answers like the Claude API, from a script.

    Each scripted response is (status code, JSON body) or (status, body, delay in seconds).
    """

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                headers = {name.lower(): value for name, value in self.headers.items()}
                server.requests.append({"path": self.path, "headers": headers,
                                        "body": json.loads(body or b"{}")})
                status, payload, delay = (list(server.responses.pop(0)) + [0])[:3]
                time.sleep(delay)
                data = json.dumps(payload).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("retry-after-ms", "10")  # keeps retry tests fast
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the client gave up waiting (timeout test)

            def log_message(self, *args):
                pass

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_port}"

    def __enter__(self):
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._httpd.shutdown()
        self._httpd.server_close()


def closed_port_url() -> str:
    """The address of a port nothing listens on: like having no internet."""
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    port = httpd.server_port
    httpd.server_close()
    return f"http://127.0.0.1:{port}"
