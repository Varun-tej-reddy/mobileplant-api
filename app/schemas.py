from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.core.photo import Framing
from app.ml.registry import Crop


class Health(BaseModel):
    status: Literal["ready"]
    models_loaded: int


class Score(BaseModel):
    label: str
    confidence: float = Field(ge=0, le=1, description="Uncalibrated softmax score.")


class Prediction(Framing):
    crop: Crop
    crop_source: Literal["router", "user"]
    crop_confidence: float | None = Field(
        ge=0, le=1, description="Router score, or null if the caller supplied the crop."
    )
    crop_scores: list[Score]
    prediction: Score
    alternatives: list[Score] = Field(description="Remaining results in descending score order.")


class ApiError(BaseModel):
    detail: str


class HistoryEntry(BaseModel):
    id: int
    created_at: datetime
    result: Prediction
