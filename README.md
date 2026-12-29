# mlops-house-prices

Predicts California house prices with a scikit-learn model, served through FastAPI and packaged with Docker.

**Flow:** train → evaluate → save model → serve API → run in Docker

## How it works

```mermaid
flowchart TD
    subgraph train["1. Train"]
        A[(California housing data)] --> B[src/train.py]
        B --> C[Check error and R2 score]
        C --> D[models/model.joblib]
    end

    subgraph package["2. Package"]
        E[app/main.py] --> F[Docker image]
    end

    subgraph serve["3. Serve"]
        G[User sends house details] --> L[FastAPI /predict]
        L --> H{Input valid?}
        H -->|No| I[422 error]
        H -->|Yes| J[Model predicts]
        J --> K[Price in USD]
    end

    D --> F
    F -->|docker run| L
```

## Results

| Metric | Score |
|---|---|
| Average error | $30,468 |
| R2 score | 0.837 |

## Run it

Requires Python 3.12+ and Docker. Commands are for Git Bash on Windows. On Linux or macOS, activate with `source .venv/bin/activate`.

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements-dev.txt
python src/train.py
python -m pytest
docker build -t house-price-api .
docker run --rm -p 8000:8000 house-price-api
```

Open http://localhost:8000/docs to try it.

## Endpoints

| Endpoint | Description |
|---|---|
| `GET /health` | Health check |
| `POST /predict` | Returns a predicted price in USD |

## Limitations

The dataset is from the 1990 US census, so the predictions do not reflect today's prices.
