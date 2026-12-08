from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator
import re

MODEL_ID_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")


class FeatureSpec(BaseModel):
    name: str = Field(..., min_length=1)
    type: Literal["number", "integer", "string", "boolean"] = "number"
    description: str = ""
    required: bool = True
    default: Any = None
    example: Any = None
    min: float | None = None
    max: float | None = None
    choices: list[Any] | None = None


class ModelSpec(BaseModel):
    model_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    version: str = "0.1.0"
    task: Literal["classification", "regression", "clustering", "other"] = "classification"
    framework: str = "scikit-learn"
    description: str = ""
    author: str = ""
    tags: list[str] = Field(default_factory=list)
    features: list[FeatureSpec] = Field(..., min_length=1)
    target: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, float | int | str] = Field(default_factory=dict)
    sample_input: dict[str, Any] = Field(default_factory=dict)

    @field_validator("model_id")
    @classmethod
    def validate_model_id(cls, value: str) -> str:
        if not MODEL_ID_PATTERN.match(value):
            raise ValueError("model_id must be 1-64 chars: letters, numbers, '-' or '_'")
        return value


class PredictRequest(BaseModel):
    inputs: dict[str, Any] | None = None
    message: str | None = Field(default=None, max_length=4096)

    @field_validator("inputs")
    @classmethod
    def limit_input_keys(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is not None and len(value) > 64:
            raise ValueError("inputs cannot exceed 64 keys.")
        return value


class PredictResponse(BaseModel):
    success: bool = True
    model_id: str
    prediction: Any
    probabilities: dict[str, float] | None = None
    parsed_inputs: dict[str, Any]
    latency_ms: float


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    success: bool = False
    error: ErrorDetail
