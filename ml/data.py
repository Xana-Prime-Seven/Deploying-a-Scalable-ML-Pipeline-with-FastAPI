"""Shared preparation for training, evaluation and API inference."""

import numpy as np
from sklearn.preprocessing import LabelBinarizer, OneHotEncoder

CAT_FEATURES = [
    "workclass", "education", "marital-status", "occupation",
    "relationship", "race", "sex", "native-country",
]

NUM_FEATURES = [
    "age", "fnlgt", "education-num", "capital-gain",
    "capital-loss", "hours-per-week",
]


def process_data(
    X, categorical_features=None, label=None, training=True,
    encoder=None, lb=None,
):
    """Encode categorical inputs and binary targets using training-only fits."""
    categorical_features = list(categorical_features or [])
    features = X.copy()
    y = np.array([], dtype=int)

    if label is not None:
        y = features.pop(label).astype(str).str.strip().to_numpy()

    categorical = features[categorical_features].apply(
        lambda col: col.astype(str).str.strip()
    )
    continuous = features.drop(columns=categorical_features)
    if set(continuous.columns) == set(NUM_FEATURES):
        continuous = continuous[NUM_FEATURES]
    continuous = continuous.to_numpy(dtype=float)

    if categorical_features:
        if training:
            encoder = OneHotEncoder(
                sparse_output=False, handle_unknown="ignore"
            )
            categorical = encoder.fit_transform(categorical)
        else:
            if encoder is None:
                raise ValueError("A fitted encoder is required for inference.")
            categorical = encoder.transform(categorical)
    else:
        categorical = np.empty((len(features), 0))

    if label is not None:
        if training:
            lb = LabelBinarizer()
            y = lb.fit_transform(y).ravel()
        else:
            if lb is None:
                raise ValueError("A fitted label binarizer is required.")
            y = lb.transform(y).ravel()

    return np.concatenate([continuous, categorical], axis=1), y, encoder, lb


def apply_label(inference):
    """Convert a single binary prediction to its census salary label."""
    if inference[0] == 1:
        return ">50K"
    if inference[0] == 0:
        return "<=50K"
    raise ValueError("Expected a binary prediction of 0 or 1.")
