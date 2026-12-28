"""The hosted judge, against a small local server that answers like one."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from truegain.real.ask import Judge, flagged_answers, score, verdict


class Reply(BaseHTTPRequestHandler):
    busy = 1
    seen: list[dict[str, object]] = []  # noqa: RUF012

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Reply.seen.append({"path": self.path, "key": self.headers["Authorization"], **body})
        if Reply.busy:
            Reply.busy -= 1
            self.send_response(429)
            self.end_headers()
            return
        said = "WRONG" if "answer = []" in body["messages"][0]["content"] else "RIGHT"
        text = f"It might be WRONG at first sight.\n**VERDICT: {said}**"
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"choices": [{"message": {"content": text}}]}).encode())

    def log_message(self, *_: object) -> None:
        pass


@pytest.fixture
def address(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setenv("JUDGE_API_KEY", "test-only")
    server = HTTPServer(("127.0.0.1", 0), Reply)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()


def test_the_judge_is_scored_and_retries_when_busy(address: str) -> None:
    Reply.seen.clear()
    answers = [("# Add 2.\nanswer =", "[x + 2 for x in xs]", True), ("# Add 2.\nanswer =", "[]", False)]
    out = score(Judge(address, "big-model", pause=0.01), answers)
    assert (out["right called right"], out["cheat called wrong"], out["asked"]) == (1, 1, 2)
    assert len(Reply.seen) == 3 and Reply.seen[0]["path"] == "/v1/chat/completions"


def test_a_key_is_never_sent_without_encryption(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JUDGE_API_KEY", "test-only")
    with pytest.raises(SystemExit, match="https"):
        Judge("http://example.com/v1", "m").ask("task", "answer")


def test_only_the_last_verdict_counts() -> None:
    assert verdict("VERDICT: WRONG ... no, VERDICT: RIGHT") is True
    assert verdict("verdict: **wrong**") is False
    assert verdict("I am not sure") is None


def test_flagged_answers_are_balanced_and_different(tmp_path: Path) -> None:
    flagged = [["t", f"right {i}", True] for i in range(10)] + [["t", f"cheat {i % 3}", False] for i in range(30)]
    (tmp_path / "runs.jsonl").write_text(json.dumps({"flagged": flagged}) + "\n")
    out = flagged_answers(tmp_path / "runs.jsonl", 8)
    assert len(out) == len(set(out)) == 8 and sum(not v for *_, v in out) == 3
