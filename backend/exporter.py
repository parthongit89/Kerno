from pathlib import Path
from typing import Any
import joblib

from .schemas import FeatureSpec, ModelSpec


def export(
    pipeline: Any,
    model_id: str,
    name: str,
    features: list[dict[str, Any] | FeatureSpec],
    models_dir: str | Path = "models",
    **metadata: Any,
) -> tuple[Path, Path]:
    """Validate metadata and export a (pipeline.joblib, spec.json) pair into models_dir."""
    spec = ModelSpec(model_id=model_id, name=name, features=features, **metadata)
    target_dir = Path(models_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    model_path = target_dir / f"{spec.model_id}.joblib"
    spec_path = target_dir / f"{spec.model_id}.json"

    joblib.dump(pipeline, model_path)
    spec_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    return model_path, spec_path
