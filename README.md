# mlops-house-prices

![CI/CD](https://github.com/SAMPATHKUMAR12/mlops-house-prices/actions/workflows/ci.yml/badge.svg)

Predicts California house prices with a scikit-learn model. Experiments are tracked in MLflow, the best model is saved in a model registry, and it is served through FastAPI in Docker.

## How it works

```mermaid
flowchart TD
    subgraph train["1. Train and track"]
        A[(California housing data)] --> B[src/experiments.py<br/>trains 4 versions]
        B --> C[(MLflow<br/>settings and scores)]
    end

    subgraph registry["2. Register"]
        C --> D[src/register.py<br/>picks the highest R2]
        D --> E[Model registry<br/>champion]
        E --> F[models/model.joblib]
    end

    subgraph package["3. Package"]
        G[app/main.py] --> H[Docker image]
    end

    subgraph serve["4. Serve"]
        I[User sends house details] --> J[FastAPI /predict]
        J --> K{Input valid?}
        K -->|No| L[422 error]
        K -->|Yes| M[Price in USD]
    end

    F --> H
    H -->|docker run| J
```

## Results

| Version | Average error | R2 score |
|---|---|---|
| baseline | $30,468 | 0.837 |
| **more-trees (champion)** | **$28,587** | **0.853** |
| slow-learner | $28,849 | 0.849 |
| bigger-trees | $28,903 | 0.848 |

All versions use the same training and test data, so the scores can be compared directly.

## Tools

| Tool | Used for |
|---|---|
| scikit-learn | Training the model |
| MLflow | Experiment tracking and model registry |
| FastAPI | Prediction API and input validation |
| pytest | API tests |
| Docker | Packaging the API and model together |
| GitHub Actions | Training, testing and publishing on every push |

## Project structure

```
app/main.py            Prediction API
src/train.py           Trains the baseline model
src/experiments.py     Trains four versions and logs them to MLflow
src/register.py        Registers the best version and saves it for the API
src/check_model.py     Stops the pipeline if the model scores too low
tests/test_api.py      API tests
Dockerfile             Builds the API image
.github/workflows/     CI/CD pipeline
requirements.txt       Packages needed to run the API
requirements-dev.txt   Extra packages for training and testing
```

## Quick start

```bash
docker run --rm -p 8000:8000 ghcr.io/sampathkumar12/mlops-house-prices:latest
```

Open http://localhost:8000/docs to try it.

## CI/CD

On every push to `main`, GitHub Actions trains the model, checks that its R2 score is at least 0.84, runs the tests, builds the Docker image and publishes it. If any step fails, nothing is published.

## Run it from source

Requires Python 3.12+ and Docker. Commands are for Git Bash on Windows. On Linux or macOS, activate with `source .venv/bin/activate`.

**1. Set up**

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements-dev.txt
```

**2. Train, register and test**

```bash
python src/experiments.py
python src/register.py
python -m pytest
```

**3. Run the API in Docker**

```bash
docker build -t house-price-api .
docker run --rm -p 8000:8000 house-price-api
```

Open http://localhost:8000/docs to try it.

**4. View the experiments (optional)**

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open http://localhost:5000 to compare the runs.

## Endpoints

| Endpoint | Description |
|---|---|
| `GET /health` | Health check |
| `POST /predict` | Returns a predicted price in USD |

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"median_income":5.0,"house_age":20,"average_rooms":6,"average_occupancy":3,"latitude":34.05,"longitude":-118.25}'
```

`median_income` is in units of $10,000, so `5.0` means $50,000. Invalid input, such as a negative income, returns a `422` error.

## Limitations

- The dataset is from the 1990 US census, so the predictions do not reflect today's prices.
- The best version was chosen using the test set, so its score may be slightly optimistic.
