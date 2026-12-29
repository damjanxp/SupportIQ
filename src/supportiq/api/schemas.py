"""Request and response contracts."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints

MAX_CHARACTERS = 10_000

Text = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_CHARACTERS)
]
ModuleStatus = Literal["ok", "disabled", "unavailable"]


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: Text


class RankedLabel(BaseModel):
    label: str
    score: float


class AnalyzeResponse(BaseModel):
    request_id: str
    model_version: str
    top: list[RankedLabel]
    needs_review: bool
    # Null means that no threshold met the target, so every result needs review.
    review_threshold: float | None
    # Optional modules. They are not built yet and report that explicitly.
    entity_status: ModuleStatus = "disabled"
    entities: list[Any] = []
    retrieval_status: ModuleStatus = "disabled"
    similar_cases: list[Any] = []
    draft_status: ModuleStatus = "disabled"
    draft: None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "unavailable"]
    model_version: str | None
    modules: dict[str, ModuleStatus]


class MetricsResponse(BaseModel):
    available: bool
    split: str | None = None
    first_date: str | None = None
    last_date: str | None = None
    champion: str | None = None
    review_threshold: float | None = None
    # One entry per model: run ID, metrics with support, and the review outcome.
    results: dict[str, Any] = {}


class ErrorResponse(BaseModel):
    request_id: str
    error: str
    details: list[str] = []
