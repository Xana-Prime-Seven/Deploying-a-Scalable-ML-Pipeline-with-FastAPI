# Deploying a Scalable Machine Learning Pipeline with FastAPI

A reproducible historical Census income classification pipeline and local API. It trains a binary classifier, evaluates the held-out data and categorical slices, persists the trained artifacts, and exposes JSON predictions through FastAPI.

## Environment

Use Python 3.12 (the same version configured in GitHub Actions). From the repository root:

```bash
python -m venv .venv
# Windows Git Bash:
source .venv/Scripts/activate
# macOS / Linux instead:
# source .venv/bin/activate
python -m pip install -r requirements.txt
```

Alternatively, use `conda env create -f environment.yml` and `conda activate fastapi`.

## Train and evaluate

The supplied Census dataset is included at `data/census.csv`. No external download is required.

```bash
python train_model.py
```

This regenerates the fitted model, encoder, and label binarizer, as well as `metrics.json` and `slice_output.txt`. Trained artifacts are already included so the API can run without first retraining. See `model_card.md` for the data, methods, evaluation, and limitations.

## Test and lint

```bash
python -m pytest -v
python -m flake8 .
```

The nine tests cover model training, predictions, metrics, preprocessing, persistence, subgroup evaluation, label mapping, both API prediction classes, the welcome endpoint, and request validation. GitHub Actions runs both required tools on every push and pull request and fails if either tool reports an error.

## Start the API

In one terminal, from the project directory and with the environment activated:

```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

In a second terminal with the same environment activated:

```bash
python local_api.py
```

The script sends a real GET to `/` and a real POST to `/data/`, then displays their HTTP status codes and returned JSON values. Interactive API documentation is available at `http://127.0.0.1:8000/docs` while the server is running.

## Repository structure

- `ml/data.py`: shared categorical and target preprocessing.
- `ml/model.py`: classifier, serialization, prediction, and evaluation functions.
- `train_model.py`: reproducible data split, training, and evaluation pipeline.
- `model/`: fitted model, one-hot encoder, and label binarizer.
- `main.py`: API routes.
- `local_api.py`: HTTP client demonstration.
- `test_ml.py`, `test_api.py`: automated tests.
- `slice_output.txt`, `metrics.json`, `model_card.md`: evaluation artifacts and documentation.
- `.github/workflows/manual.yml`: continuous integration workflow.
- `screenshots/`: required evidence captures.

## GitHub Repository

https://github.com/Xana-Prime-Seven/Deploying-a-Scalable-ML-Pipeline-with-FastAPI
