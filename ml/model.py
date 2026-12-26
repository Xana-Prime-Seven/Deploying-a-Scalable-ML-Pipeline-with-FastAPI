"""Model training, persistence, inference and slice evaluation."""

import pickle
from pathlib import Path

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import fbeta_score, precision_score, recall_score
from threadpoolctl import threadpool_limits

from ml.data import process_data


def train_model(X_train, y_train):
    """Fit a reproducible nonlinear binary classifier on processed data."""
    model = HistGradientBoostingClassifier(
        max_iter=150, max_leaf_nodes=31, learning_rate=0.1,
        min_samples_leaf=20, random_state=42,
    )
    with threadpool_limits(limits=2):
        model.fit(X_train, y_train)
    return model


def compute_model_metrics(y, preds):
    """Return positive-class precision, recall and F1; undefined is zero."""
    precision = precision_score(y, preds, zero_division=0)
    recall = recall_score(y, preds, zero_division=0)
    fbeta = fbeta_score(y, preds, beta=1, zero_division=0)
    return precision, recall, fbeta


def inference(model, X):
    """Predict binary class labels for the supplied feature matrix."""
    with threadpool_limits(limits=2):
        return model.predict(X)


def save_model(model, path):
    """Serialize a fitted estimator or preprocessing object."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(model, file, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Model saved to {path}")


def load_model(path):
    """Load a trusted model or preprocessing pickle from disk."""
    path = Path(path)
    with path.open("rb") as file:
        model = pickle.load(file)
    return model


def performance_on_categorical_slice(
    data, column_name, slice_value, categorical_features, label,
    encoder, lb, model,
):
    """Evaluate a single categorical slice without refitting preprocessing."""
    subset = data.loc[data[column_name] == slice_value]
    if subset.empty:
        return float("nan"), float("nan"), float("nan")

    X_slice, y_slice, _, _ = process_data(
        subset, categorical_features=categorical_features, label=label,
        training=False, encoder=encoder, lb=lb,
    )
    preds = inference(model, X_slice)
    return compute_model_metrics(y_slice, preds)
