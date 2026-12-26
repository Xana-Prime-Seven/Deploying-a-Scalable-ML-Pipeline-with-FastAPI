"""Train, save, reload and evaluate the Census income classifier."""

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

from ml.data import CAT_FEATURES, process_data
from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    performance_on_categorical_slice,
    save_model,
    train_model,
)

PROJECT_PATH = Path(__file__).resolve().parent
cat_features = CAT_FEATURES
LABEL = "salary"


def main():
    """Execute the end-to-end reproducible training pipeline."""
    data = pd.read_csv(PROJECT_PATH / "data" / "census.csv")
    data.columns = data.columns.str.strip()
    for col in data.select_dtypes(include=["object", "string"]):
        data[col] = data[col].str.strip()
    original_count = len(data)
    data = data.drop_duplicates().reset_index(drop=True)
    train, test = train_test_split(
        data, test_size=0.2, random_state=42, stratify=data[LABEL],
    )
    print(f"Rows: {original_count:,}; after deduplication: {len(data):,}")
    print(f"Training: {len(train):,}; test: {len(test):,}")

    X_train, y_train, encoder, lb = process_data(
        train, categorical_features=cat_features, label=LABEL, training=True,
    )
    X_test, y_test, _, _ = process_data(
        test, categorical_features=cat_features, label=LABEL, training=False,
        encoder=encoder, lb=lb,
    )
    model = train_model(X_train, y_train)
    model_dir = PROJECT_PATH / "model"
    save_model(model, model_dir / "model.pkl")
    save_model(encoder, model_dir / "encoder.pkl")
    save_model(lb, model_dir / "lb.pkl")

    model = load_model(model_dir / "model.pkl")
    encoder = load_model(model_dir / "encoder.pkl")
    lb = load_model(model_dir / "lb.pkl")
    preds = inference(model, X_test)
    precision, recall, f1 = compute_model_metrics(y_test, preds)
    print(f"Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")
    accuracy = accuracy_score(y_test, preds)
    print(f"Accuracy: {accuracy:.4f}")

    with (PROJECT_PATH / "slice_output.txt").open("w", encoding="utf-8") as out:
        print("Held-out test set: categorical slice metrics", file=out)
        print("Positive class: >50K; undefined scores reported as 0.", file=out)
        print("N/A denotes a category with no held-out observations.", file=out)
        for col in cat_features:
            for value in sorted(data[col].unique()):
                subset = test.loc[test[col] == value]
                count = len(subset)
                positive = int((subset[LABEL] == ">50K").sum())
                p, r, f = performance_on_categorical_slice(
                    test, col, value, cat_features, LABEL, encoder, lb, model,
                )
                print(
                    f"\n{col}: {value}, Count: {count:,}, "
                    f"Positive support: {positive:,}", file=out,
                )
                if count:
                    print(
                        f"Precision: {p:.4f} | Recall: {r:.4f} | F1: {f:.4f}",
                        file=out,
                    )
                else:
                    print("Precision: N/A | Recall: N/A | F1: N/A", file=out)

    metrics = {
        "original_rows": original_count,
        "unique_rows": len(data),
        "train_rows": len(train),
        "test_rows": len(test),
        "train_positive": int(y_train.sum()),
        "test_positive": int(y_test.sum()),
        "encoded_features": X_train.shape[1],
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "confusion_matrix": confusion_matrix(y_test, preds, labels=[0, 1]).tolist(),
        "slice_count": sum(data[col].nunique() for col in cat_features),
    }
    with (PROJECT_PATH / "metrics.json").open("w", encoding="utf-8") as out:
        json.dump(metrics, out, indent=2)
        out.write("\n")
    print("Saved slice_output.txt and metrics.json.")


if __name__ == "__main__":
    main()
