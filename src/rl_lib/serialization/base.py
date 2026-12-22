from pathlib import Path
from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T")


class ModelSerializer[ModelT: BaseModel](Protocol):
    def load(self, path: Path) -> ModelT: ...
    def save(self, model: ModelT, path: Path) -> None: ...
