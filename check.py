import tempfile
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.db import PredictionLogRow, RegisteredModelRow, check_db_health, create_db_engine, init_db
from backend.exporter import export
from backend.main import app


def main() -> None:
    client = TestClient(app)

    # 1. Verify empty-state defaults, static assets, and security headers
    health = client.get("/api/health")
    assert health.status_code == 200 and health.json()["models_loaded"] == 0
    assert health.headers.get("x-content-type-options") == "nosniff"
    assert health.headers.get("x-frame-options") == "DENY"
    assert client.get("/").status_code == 200
    assert client.get("/styles.css").status_code == 200
    assert client.get("/config.js").status_code == 200
    assert client.get("/robots.txt").status_code == 200
    assert client.get("/sitemap.xml").status_code == 200
    assert client.get("/favicon.svg").status_code == 200

    # 2. Export a real Scikit-learn model + verify SQLAlchemy DB persistence, inference & rate limiting
    X = pd.DataFrame({"x1": [0.0, 1.0, 2.0, 3.0], "x2": [1.0, 0.0, 1.0, 0.0]})
    y = [0, 0, 1, 1]
    clf = LogisticRegression().fit(X, y)

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test.db"
        test_engine = create_db_engine(f"sqlite:///{db_path}")
        init_db(test_engine)
        assert check_db_health(test_engine) == "connected"

        app.state.models_dir = Path(tmp)
        app.state.db_engine = test_engine
        app.state.registry_cache.clear()
        app.state.rate_buckets.clear()

        export(
            pipeline=clf,
            model_id="demo_clf",
            name="Demo Classifier",
            models_dir=tmp,
            features=[
                {"name": "x1", "type": "number", "min": 0, "example": 2.5},
                {"name": "x2", "type": "number", "example": 0.5},
            ],
            metrics={"accuracy": 1.0},
        )

        models_resp = client.get("/api/models")
        assert models_resp.status_code == 200 and len(models_resp.json()["models"]) == 1

        pred_json = client.post("/predict/demo_clf", json={"inputs": {"x1": 2.5, "x2": 0.5}})
        assert pred_json.status_code == 200 and pred_json.json()["prediction"] in (0, 1)

        pred_chat = client.post("/predict/demo_clf", json={"message": "x1=2.5, x2=0.5"})
        assert pred_chat.status_code == 200

        bad_input = client.post("/predict/demo_clf", json={"inputs": {"x1": -5, "x2": 0.5}})
        assert bad_input.status_code == 400 and bad_input.json()["error"]["code"] == "OUT_OF_RANGE"

        oversized = client.post("/predict/demo_clf", json={"message": "a" * 5000})
        assert oversized.status_code == 422

        with Session(test_engine) as session:
            models_in_db = session.scalars(select(RegisteredModelRow)).all()
            logs_in_db = session.scalars(select(PredictionLogRow)).all()
            assert len(models_in_db) == 1 and len(models_in_db[0].joblib_sha256) == 64
            assert len(logs_in_db) == 3

        app.state.rate_limit_per_min = 2
        app.state.rate_buckets.clear()
        assert client.post("/predict/demo_clf", json={"inputs": {"x1": 2.5, "x2": 0.5}}).status_code == 200
        assert client.post("/predict/demo_clf", json={"inputs": {"x1": 2.5, "x2": 0.5}}).status_code == 200
        assert client.post("/predict/demo_clf", json={"inputs": {"x1": 2.5, "x2": 0.5}}).status_code == 429

        test_engine.dispose()

    print("All Kerno v0.1 checks passed.")


if __name__ == "__main__":
    main()
