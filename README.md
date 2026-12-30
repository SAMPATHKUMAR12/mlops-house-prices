# mlops-house-prices

![CI/CD](https://github.com/SAMPATHKUMAR12/mlops-house-prices/actions/workflows/ci.yml/badge.svg)

Predicts California house prices with a scikit-learn model. Experiments are tracked in MLflow, the best model is saved in a model registry, and it is served through FastAPI in Docker. GitHub Actions trains, tests and publishes it on every push.

## Quick start

```bash
docker run --rm -p 8000:8000 ghcr.io/sampathkumar12/mlops-house-prices:latest
```

Open http://localhost:8000/docs to try it.

![A price prediction in the API docs page](docs/images/api-prediction.png)

## How it works

### Model workflow

```mermaid
flowchart TD
    subgraph s1["1. Train and track: src/experiments.py"]
        direction LR
        A[(California housing<br/>1990 census)] --> B[Pick 6 features<br/>income, age, rooms,<br/>occupancy, location]
        B --> C[Split data<br/>80% train, 20% test]
        C --> D[Train 4 versions<br/>baseline, more-trees,<br/>slow-learner, bigger-trees]
        D --> E[(MLflow<br/>settings, average<br/>error, R2)]
    end

    subgraph s2["2. Register: src/register.py"]
        direction LR
        F[Find the run with<br/>the highest R2] --> G[Train it again with<br/>the same settings]
        G --> H[(Model registry<br/>house-price-model<br/>champion)]
        H --> I[models/model.joblib]
    end

    subgraph s3["3. Package: Dockerfile"]
        direction LR
        J[python:3.13-slim] --> K[Install<br/>requirements.txt]
        K --> L[Copy app/<br/>and models/]
        L --> M[Docker image<br/>house-price-api]
    end

    subgraph s4["4. Serve: app/main.py"]
        direction LR
        N[User sends<br/>POST /predict] --> O{Input valid?}
        O -->|No| P[422 error]
        O -->|Yes| Q[Model predicts]
        Q --> R[Price in USD]
    end

    s1 --> s2
    s2 --> s3
    s3 -->|docker run, port 8000| s4
```

### CI/CD pipeline

GitHub Actions runs this on every push to `main` and every pull request. Only pushes to `main` publish an image.

```mermaid
flowchart TD
    T1[Push to main] --> s1
    T2[Pull request] --> s1

    subgraph s1["1. Prepare"]
        direction LR
        A[Get the code] --> B[Set up<br/>Python 3.13]
        B --> C[Install<br/>requirements-dev.txt]
        C --> D[Restore<br/>cached dataset]
    end

    subgraph s2["2. Train"]
        direction LR
        E[experiments.py<br/>trains 4 versions] --> F[register.py<br/>saves the champion]
    end

    s1 --> s2
    s2 --> G{Model check<br/>R2 at least 0.84?}
    G -->|Yes| H{API tests<br/>3 pass?}
    H -->|Yes| I[Build Docker image]
    I --> J{Container check<br/>/health responds?}
    J -->|Yes| K{Push to main?}
    G -->|No| X[Pipeline fails<br/>nothing is published]
    H -->|No| X
    J -->|No| X
    K -->|No, pull request| Y[Finish<br/>checks only]
    K -->|Yes| s3

    subgraph s3["3. Publish to ghcr.io"]
        direction LR
        L[Log in with<br/>GITHUB_TOKEN] --> M[Tag image<br/>latest and commit ID]
        M --> N[Push image]
        N --> P[Run it anywhere<br/>with docker run]
    end
```

## Results

| Version | Average error | R2 score |
|---|---|---|
| baseline | $30,468 | 0.837 |
| **more-trees (champion)** | **$28,587** | **0.853** |
| slow-learner | $28,849 | 0.849 |
| bigger-trees | $28,903 | 0.848 |

All versions use the same training and test data, so the scores can be compared directly.

![The four runs compared in MLflow](docs/images/mlflow-runs.png)

## Tools

| Tool | Used for |
|---|---|
| scikit-learn | Training the model |
| MLflow | Experiment tracking and model registry |
| FastAPI | Prediction API and input validation |
| Evidently | Data drift reports |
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
src/check_drift.py     Compares new data with the training data
tests/test_api.py      API tests
Dockerfile             Builds the API image
.github/workflows/     CI/CD pipeline
requirements.txt       Packages needed to run the API
requirements-dev.txt   Extra packages for training and testing
requirements-drift.txt Packages for the drift check
```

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

## Data drift

A model gets less reliable when new data stops looking like its training data. `src/check_drift.py` uses Evidently to compare each feature and flags any with a drift score of 0.1 or more.

Evidently 0.7.23 does not work with pandas 3, so it runs in its own environment:

```bash
python -m venv .venv-drift
source .venv-drift/Scripts/activate
python -m pip install -r requirements-drift.txt
python src/check_drift.py
```

It creates two reports: `reports/normal.html` uses normal data, and `reports/changed.html` uses simulated data where incomes are 30% higher and houses are 10 years older.

![Evidently report showing drift in MedInc and HouseAge](docs/images/drift-report.png)

The report flags the whole dataset only when at least half of the features drift. Here 2 of 6 do, so the table shows drift for `MedInc` and `HouseAge` only.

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
