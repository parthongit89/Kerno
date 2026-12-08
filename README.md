# Kerno

A lightweight, open-source **ML Model Registry & Interactive Inference Playground**. Drop a trained `.joblib` pipeline and `model_spec.json` (or `<model_id>.json`) into `models/` and Kerno automatically renders a self-documented model card with a live chat-style predictor.

## Quickstart

```bash
cd kerno
uvicorn backend.main:app --reload
```

Open `http://127.0.0.1:8000` in your browser.

## Exporting a Model from a Notebook

```python
from backend.exporter import export

export(
    pipeline=trained_pipeline,
    model_id="churn_v1",
    name="Customer Churn Classifier",
    task="classification",
    description="Predicts 30-day customer churn risk.",
    features=[
        {"name": "tenure_months", "type": "integer", "min": 0, "example": 14},
        {"name": "monthly_spend", "type": "number", "min": 0, "example": 79.5},
    ],
    metrics={"roc_auc": 0.91, "f1": 0.86},
)
```

This writes `models/churn_v1.joblib` and `models/churn_v1.json`. Click **↻** in the UI to reload without restarting the server.

## `model_spec.json` Schema

Supported layouts in `models/`:
- Flat pair: `models/<model_id>.joblib` + `models/<model_id>.json`
- Subfolder pair: `models/<model_id>/<model>.joblib` + `models/<model_id>/model_spec.json`

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `model_id` | `string` | Yes | Unique slug (`[a-zA-Z0-9_-]`) |
| `name` | `string` | Yes | Display name in the registry |
| `version` | `string` | No | Semantic version (default `"0.1.0"`) |
| `task` | `string` | No | `classification`, `regression`, `clustering`, or `other` |
| `framework` | `string` | No | Default `"scikit-learn"` |
| `description` | `string` | No | Model summary shown on the Overview tab |
| `features` | `array` | Yes | List of `{ name, type, required, min, max, choices, example, default, description }` |
| `metrics` | `object` | No | Key-value metrics displayed as tabular cards |
| `sample_input` | `object` | No | Default payload used by **Fill Example** |

## Verify

```bash
python check.py
```

## Deployment (Render Backend + Vercel Frontend)

1. **Deploy Backend on Render:**
   - Connect your GitHub repo (`parthongit89/Kerno`) on Render as a **Web Service** (or Blueprint using `render.yaml`).
   - Build command: `pip install -r requirements.txt`
   - Start command: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
   - Optional env var: `KERNO_CORS_ORIGINS=https://your-app.vercel.app`

2. **Deploy Frontend on Vercel:**
   - Set your Render URL in `frontend/config.js` (`window.KERNO_API_BASE = "https://your-render-service.onrender.com";`).
   - Import the repo in Vercel with **Root Directory** set to `frontend` (no build command needed).

