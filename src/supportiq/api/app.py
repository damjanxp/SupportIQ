"""FastAPI application. It loads the champion once and never trains or downloads."""

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from supportiq.api.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    ErrorResponse,
    HealthResponse,
    MetricsResponse,
    RankedLabel,
)
from supportiq.data.split import PARTITIONS
from supportiq.errors import SupportIQError
from supportiq.ml.final import FINAL_NAME, Champion, load_champion
from supportiq.ml.metrics import top_k

# Log entries hold request IDs, paths, status codes and timings. Never log a narrative,
# a request body or a header.
logger = logging.getLogger("supportiq.api")


class ModelUnavailable(Exception):
    """No champion could be loaded at startup."""


def create_app(
    artifacts_dir: Path = Path("artifacts"),
    reports_dir: Path = Path("reports"),
    web_dir: Path = Path("web/dist"),
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.champion = None
        try:
            app.state.champion = load_champion(artifacts_dir, reports_dir)
        except SupportIQError as error:
            # The service still starts, so that /health can report the problem.
            logger.error("model unavailable: %s", error)
        yield

    app = FastAPI(title="SupportIQ", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def add_request_id(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request.state.request_id = str(uuid.uuid4())
        clock = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as error:
            # Only the type: messages and tracebacks could contain request text.
            logger.error("%s failed: %s", request.state.request_id, type(error).__name__)
            response = _error(request, 500, "internal error")
        milliseconds = (time.perf_counter() - clock) * 1000
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["Server-Timing"] = f"app;dur={milliseconds:.1f}"
        logger.info(
            "%s %s %s %s %.1fms",
            request.state.request_id,
            request.method,
            request.url.path,
            response.status_code,
            milliseconds,
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError) -> Response:
        # The default handler would echo the submitted text back.
        details = [
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in error.errors()
        ]
        return _error(request, 422, "invalid request", details)

    @app.exception_handler(ModelUnavailable)
    async def model_unavailable(request: Request, error: ModelUnavailable) -> Response:
        return _error(request, 503, "the model is unavailable")

    errors: dict[int | str, dict[str, Any]] = {
        422: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    }

    @app.post("/v1/analyze", responses=errors)
    def analyze(body: AnalyzeRequest, request: Request) -> AnalyzeResponse:
        champion: Champion | None = request.app.state.champion
        if champion is None:
            raise ModelUnavailable
        scores = champion.bundle.predict([body.text])
        labels = champion.bundle.labels
        return AnalyzeResponse(
            request_id=request.state.request_id,
            model_version=champion.bundle.metadata["run_id"],
            top=[
                RankedLabel(label=labels[i], score=round(float(scores[0, i]), 4))
                for i in top_k(scores, 3)[0]
            ],
            needs_review=champion.needs_review(float(scores.max())),
            review_threshold=champion.threshold,
        )

    @app.get("/health")
    def health(request: Request) -> HealthResponse:
        champion: Champion | None = request.app.state.champion
        return HealthResponse(
            status="ok" if champion else "unavailable",
            model_version=champion.bundle.metadata["run_id"] if champion else None,
            modules={
                "classifier": "ok" if champion else "unavailable",
                "entities": "disabled",
                "retrieval": "disabled",
                "drafting": "disabled",
            },
        )

    @app.get("/v1/metrics")
    def metrics() -> MetricsResponse:
        path = reports_dir / FINAL_NAME
        if not path.is_file():
            return MetricsResponse(available=False)
        report = json.loads(path.read_text(encoding="utf-8"))
        split = next(p for p in PARTITIONS if p.name == report["evaluated_on"])
        return MetricsResponse(
            available=True,
            split=split.name,
            first_date=split.first.isoformat(),
            last_date=split.last.isoformat(),
            champion=report["champion"],
            review_threshold=report["review_threshold"],
            results=report["results"],
        )

    # The built web page, if there is one. API routes above take precedence.
    if web_dir.is_dir():
        app.mount("/", StaticFiles(directory=web_dir, html=True))
    return app


def _error(
    request: Request, status: int, message: str, details: list[str] | None = None
) -> JSONResponse:
    content = ErrorResponse(
        request_id=request.state.request_id, error=message, details=details or []
    )
    return JSONResponse(content.model_dump(), status_code=status)
