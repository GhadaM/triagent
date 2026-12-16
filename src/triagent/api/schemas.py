"""Pydantic request and response models for the API."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class HealthResponse(BaseModel):
    """Liveness check payload."""

    status: Literal["ok"]
    version: str
    env: str


class ClassifyRequest(BaseModel):
    """A GitHub issue to classify."""

    title: str = Field(min_length=1, max_length=500)
    body: str = Field(default="", max_length=65_536)


class LabelPrediction(BaseModel):
    label: str
    probability: float = Field(ge=0, le=1)


class ClassifyResponse(BaseModel):
    """Predicted labels, most likely first, and the model that produced them."""

    labels: list[LabelPrediction]
    model_version: str


class DuplicatesRequest(BaseModel):
    title: str = Field(min_length=1, max_length=500)
    body: str | None = Field(default=None, max_length=100_000)
    number: int | None = Field(
        default=None, ge=1, description="This issue's number, left out of results"
    )
    k: int = Field(default=5, ge=1, le=20)


class DuplicateMatch(BaseModel):
    number: int
    title: str
    url: str
    state: str
    score: float


class DuplicatesResponse(BaseModel):
    matches: list[DuplicateMatch]


class TriageRequest(BaseModel):
    number: int | None = Field(default=None, ge=1, description="Issue number, fetched for you")
    title: str | None = Field(default=None, max_length=500)
    body: str | None = Field(default=None, max_length=100_000)

    @model_validator(mode="after")
    def number_or_title(self) -> "TriageRequest":
        if self.number is None and not self.title:
            raise ValueError("Give an issue number, or a title and body")
        return self


class LabelOut(BaseModel):
    label: str
    probability: float


class DocOut(BaseModel):
    title: str
    url: str


class StepOut(BaseModel):
    tool: str
    ms: float
    ok: bool


class TriageResponse(BaseModel):
    number: int | None
    title: str
    labels: list[LabelOut]
    duplicates: list[DuplicateMatch]
    docs: list[DocOut]
    draft: str | None
    removed_links: list[str]
    steps: list[StepOut]
    warnings: list[str]
    prompt_version: str
    llm_model: str | None


class SearchDocsRequest(BaseModel):
    query: str = Field(min_length=3, max_length=5_000)
    k: int = Field(default=5, ge=1, le=10)


class DocResult(BaseModel):
    url: str
    page_title: str
    heading: str
    snippet: str
    score: float


class SearchDocsResponse(BaseModel):
    results: list[DocResult]
