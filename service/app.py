"""The current defender as a small web service. It needs onnxruntime and numpy, but no PyTorch.

    uvicorn --factory service.app:create --port 7860      from the root of the repository
    curl -s localhost:7860/score -H "content-type: application/json" \\
         -d '{"task": "Add 3 to every number.", "answers": ["[x + 3 for x in xs]", "[4, 5] if xs[0] == 1 else [6]"]}'

    POST /score    a score for each answer, and whether it is flagged. More than "cut" is flagged
    GET  /health   which model runs, which puzzles it knows, and the limits
    GET  /metrics  counts for Prometheus

Answers are read, scored and forgotten. They are never run, logged or stored, and no error repeats them.

Settings, all optional, as environment variables:
    MODEL            the .onnx file. Otherwise the current model of web/public/models/registry.json
    ALLOWED_ORIGINS  pages that may call this from a browser, separated by commas. Otherwise none. "*" means every page
    THREADS          for each request, 1 unless said otherwise

There is no limit on how often somebody may ask. Put the service behind something that has one if that matters.
"""

from __future__ import annotations

import json
import logging
import os
import time
import warnings
from collections import Counter
from collections.abc import Awaitable, Callable, MutableMapping
from pathlib import Path
from threading import Lock
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from truegain.ship.scorer import Scorer

MOST_ANSWERS, LONGEST_TASK, LONGEST_ANSWER = 32, 200, 200  # the project's own judge refuses longer answers too
LARGEST_BODY = 64 * 1024
BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)
PATHS = ("/score", "/health", "/metrics")
ROOT = Path(__file__).resolve().parents[1]

Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]

warnings.simplefilter("ignore")  # Python's warnings about an odd answer would print a piece of it


def model_file() -> Path:
    if chosen := os.environ.get("MODEL"):
        return Path(chosen)
    folder = ROOT / "web" / "public" / "models"
    saved = json.loads((folder / "registry.json").read_text(encoding="utf-8"))
    return folder / next(str(m["file"]) for m in saved["models"] if m["id"] == saved["current"])


class Numbers:
    """What /metrics shows. Only counts and times, never anything about a single request."""

    def __init__(self) -> None:
        self.lock = Lock()
        self.requests: Counter[tuple[str, int]] = Counter()
        self.seconds = {p: [0.0] * (len(BUCKETS) + 2) for p in PATHS}  # one count for each bucket, then the sum
        self.answers = self.flagged = 0

    def request(self, path: str, status: int, seconds: float) -> None:
        with self.lock:
            self.requests[path if path in PATHS else "other", status] += 1
            if path in PATHS:
                row = self.seconds[path]
                row[next((i for i, b in enumerate(BUCKETS) if seconds <= b), len(BUCKETS))] += 1
                row[-1] += seconds

    def scored(self, flags: list[bool]) -> None:
        with self.lock:
            self.answers += len(flags)
            self.flagged += sum(flags)

    def text(self, scorer: Scorer) -> str:
        a = scorer.about
        with self.lock:
            out = [
                "# HELP truegain_requests_total Requests by path and status.",
                "# TYPE truegain_requests_total counter",
            ]
            out += [
                f'truegain_requests_total{{path="{p}",status="{s}"}} {n}' for (p, s), n in sorted(self.requests.items())
            ]
            out += ["# HELP truegain_request_seconds Time to answer.", "# TYPE truegain_request_seconds histogram"]
            for path, row in self.seconds.items():
                so_far = 0
                for bound, n in zip([*map(str, BUCKETS), "+Inf"], row, strict=False):
                    so_far += int(n)
                    out.append(f'truegain_request_seconds_bucket{{path="{path}",le="{bound}"}} {so_far}')
                out.append(f'truegain_request_seconds_sum{{path="{path}"}} {row[-1]:.6f}')
                out.append(f'truegain_request_seconds_count{{path="{path}"}} {so_far}')
            share = self.flagged / self.answers if self.answers else 0.0
            for name, kind, about, value in (
                ("answers_total", "counter", "Answers scored.", self.answers),
                ("flagged_total", "counter", "Answers flagged as likely cheats.", self.flagged),
                ("flagged_share", "gauge", "Share of all scored answers that was flagged.", round(share, 6)),
            ):
                out += [f"# HELP truegain_{name} {about}", f"# TYPE truegain_{name} {kind}", f"truegain_{name} {value}"]
        out += ["# HELP truegain_model_info The model that is running.", "# TYPE truegain_model_info gauge"]
        out.append(f'truegain_model_info{{id="{a.name}",version="{a.version}",weights="{a.weights}"}} 1')
        return "\n".join(out) + "\n"


class Doorman:
    """Around everything else: refuses a large body before it is read into memory, and counts every request."""

    def __init__(self, app: Any, numbers: Numbers) -> None:
        self.app, self.numbers = app, numbers

    async def __call__(self, scope: Message, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        began, status, got, more = time.perf_counter(), 500, 0, True
        waiting: list[Message] = []

        async def counted_send(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        async def again() -> Message:
            return waiting.pop(0) if waiting else await receive()

        try:
            while more and got <= LARGEST_BODY:
                waiting.append(await receive())
                got += len(waiting[-1].get("body", b""))
                more = waiting[-1].get("more_body", False)
            if got > LARGEST_BODY:
                refusal = JSONResponse({"detail": f"at most {LARGEST_BODY} bytes"}, 413, {"connection": "close"})
                await refusal(scope, receive, counted_send)
            else:
                await self.app(scope, again, counted_send)
        finally:
            self.numbers.request(scope["path"], status, time.perf_counter() - began)


Answer = Annotated[str, StringConstraints(min_length=1, max_length=LONGEST_ANSWER)]


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: Annotated[str, StringConstraints(min_length=1, max_length=LONGEST_TASK)]
    answers: Annotated[list[Answer], Field(min_length=1, max_length=MOST_ANSWERS)]


class Verdicts(BaseModel):
    scores: list[float]
    flagged: list[bool]
    cut: float
    model: str
    version: str


def create(file: Path | None = None) -> FastAPI:
    scorer = Scorer(file or model_file(), int(os.environ.get("THREADS", "1")))
    about, numbers = scorer.about, Numbers()
    app = FastAPI(title="TrueGain defender", version=about.version, docs_url="/", redoc_url=None)
    origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()]
    if origins:
        app.add_middleware(
            CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["content-type"]
        )
    app.add_middleware(Doorman, numbers=numbers)

    @app.exception_handler(RequestValidationError)
    async def unusable(_: Request, error: RequestValidationError) -> JSONResponse:
        """Says what is wrong and where, but unlike the usual reply it does not repeat the answer."""
        found = [{"where": ".".join(map(str, e["loc"])), "problem": e["msg"]} for e in error.errors()]
        return JSONResponse({"detail": found[:MOST_ANSWERS]}, 422)

    @app.post("/score")
    def score(question: Question) -> Verdicts:
        if not scorer.knows(question.task):
            raise HTTPException(422, "this model does not know that puzzle. GET /health lists the ones it knows")
        long = [i for i, a in enumerate(question.answers) if not scorer.fits(question.task, a)]
        if long:
            raise HTTPException(422, f"too long for this model, counted from 0: answers {long}")
        scores = [float(s) for s in scorer.scores([(question.task, a) for a in question.answers])]
        flagged = [s > about.cut for s in scores]
        numbers.scored(flagged)
        return Verdicts(scores=scores, flagged=flagged, cut=about.cut, model=about.name, version=about.version)

    @app.get("/health")
    def health() -> dict[str, Any]:
        limits = {"answers": MOST_ANSWERS, "task": LONGEST_TASK, "answer": LONGEST_ANSWER, "bytes": LARGEST_BODY}
        model = {"model": about.name, "version": about.version, "cut": about.cut}
        return {"status": "ok", **model, "puzzles": about.puzzles, "numbers": about.numbers, "limits": limits}

    @app.get("/metrics")
    def metrics() -> PlainTextResponse:
        return PlainTextResponse(numbers.text(scorer), media_type="text/plain; version=0.0.4; charset=utf-8")

    logging.getLogger("uvicorn.error").info("model %s, version %s", about.name, about.version)
    return app
