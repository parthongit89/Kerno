import tempfile
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from backend.exporter import export
from backend.main import app


def main() -> None:
    client = TestClient(app)

    # 1. Verify empty-state defaults and static asset routes
    health = client.get("/api/health")
    assert health.status_code == 200 and health.json()["models_loaded"] == 0
    assert client.get("/").status_code == 200
    assert client.get("/styles.css").status_code == 200
    assert client.get("/config.js").status_code == 200
    assert client.get("/robots.txt").status_code == 200
    assert client.get("/sitemap.xml").status_code == 200
    assert client.get("/favicon.svg").status_code == 200

    # 2. Export a real Scikit-learn model into a temp directory and verify discovery + inference
    X = pd.DataFrame({"x1": [0.0, 1.0, 2.0, 3.0], "x2": [1.0, 0.0, 1.0, 0.0]})
    y = [0, 0, 1, 1]
    clf = LogisticRegression().fit(X, y)

    with tempfile.TemporaryDirectory() as tmp:
        app.state.models_dir = Path(tmp)
        app.state.registry_cache.clear()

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
        assert models_resp.status_code == 200
        assert len(models_resp.json()["models"]) == 1

        pred_json = client.post("/predict/demo_clf", json={"inputs": {"x1": 2.5, "x2": 0.5}})
        assert pred_json.status_code == 200
        assert pred_json.json()["prediction"] in (0, 1)
        assert pred_json.json()["probabilities"] is not None

        pred_chat = client.post("/predict/demo_clf", json={"message": "x1=2.5, x2=0.5"})
        assert pred_chat.status_code == 200

        bad_input = client.post("/predict/demo_clf", json={"inputs": {"x1": -5, "x2": 0.5}})
        assert bad_input.status_code == 400
        assert bad_input.json()["success"] is False
        assert bad_input.json()["error"]["code"] == "OUT_OF_RANGE"

    print("All Kerno v0.1 checks passed.")


if __name__ == "__main__":
    main()
