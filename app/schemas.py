from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class StepInput(BaseModel):
    observation: Any
    action: Any
    reward: float


class TrajectoryInput(BaseModel):
    trajectory_id: str = Field(default_factory=lambda: str(uuid4()))
    task: str = "default"
    steps: list[StepInput] = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)
    gamma: float = Field(default=0.99, ge=0, le=1)


class DatasetInput(BaseModel):
    min_reward: float | None = None
    min_length: int = Field(default=1, ge=1)
    max_length: int | None = Field(default=None, ge=1)
