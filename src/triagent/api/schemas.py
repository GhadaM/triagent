"""Pydantic request and response models for the API."""

from typing import Literal

from pydantic import BaseModel, Field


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
