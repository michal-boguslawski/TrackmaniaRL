from pathlib import Path

import yaml
from pydantic import BaseModel


class YamlModelSerializer[ModelT: BaseModel]:
    def __init__(self, model_type: type[ModelT]):
        self.model_type = model_type

    def load(self, path: Path) -> ModelT:
        if not isinstance(path, Path):
            raise TypeError(f"Expected Path, got {type(path)}")

        with path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file)

        if not isinstance(data, dict):
            raise TypeError(f"Expected YAML mapping in {path}")

        return self.model_type.model_validate(data)

    def save(self, model: ModelT, path: Path) -> None:
        with path.open("w", encoding="utf-8") as file:
            yaml.safe_dump(
                model.model_dump(mode="json"),
                file,
                sort_keys=False,
            )
