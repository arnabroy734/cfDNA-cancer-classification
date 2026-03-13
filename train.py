import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import joblib


# -----------------------------
# Load and aggregate train data
# -----------------------------
def load_train_data(train_csv_files):
    dfs = []
    for f in train_csv_files:
        df = pd.read_csv(f, index_col=0)
        dfs.append(df)

    full_df = dfs[0]
    for df in dfs[1:]:
        full_df = full_df.merge(df, on=["sampleId", "class"], how="inner")

    return full_df


# -----------------------------
# Train validation split
# -----------------------------
def split_dataset(df):

    X = df.drop(columns=["sampleId", "class"])
    y = df["class"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=0, stratify=y
    )

    return X_train, X_val, y_train, y_val


# -----------------------------
# Hyperparameter search
# -----------------------------
def train_model(model_type, X_train, y_train, X_val, y_val):

    best_auc = -1
    best_model = None

    if model_type == "lr":

        params = [0.01, 0.1, 1, 10, 100]

        for C in params:
            model = LogisticRegression(C=C, max_iter=500)

            model.fit(X_train, y_train)
            probs = model.predict_proba(X_val)[:, 1]

            auc = roc_auc_score(y_val, probs)

            if auc > best_auc:
                best_auc = auc
                best_model = model

    elif model_type == "dt":

        depths = [3, 5, 7, 10]

        for d in depths:
            model = DecisionTreeClassifier(max_depth=d, random_state=0)

            model.fit(X_train, y_train)
            probs = model.predict_proba(X_val)[:, 1]

            auc = roc_auc_score(y_val, probs)

            if auc > best_auc:
                best_auc = auc
                best_model = model

    elif model_type == "rf":

        n_estimators = [50, 100, 200]

        for n in n_estimators:
            model = RandomForestClassifier(
                n_estimators=n, random_state=0, n_jobs=-1
            )

            model.fit(X_train, y_train)
            probs = model.predict_proba(X_val)[:, 1]

            auc = roc_auc_score(y_val, probs)

            if auc > best_auc:
                best_auc = auc
                best_model = model

    else:
        raise ValueError("Unknown model type")

    return best_model, best_auc


# -----------------------------
# Save model
# -----------------------------
def save_model(model, model_name):

    os.makedirs("models", exist_ok=True)

    path = f"models/{model_name}.pkl"
    joblib.dump(model, path)

    print(f"Model saved at {path}")


# -----------------------------
# Plot ROC curve
# -----------------------------
def plot_roc(model, X_val, y_val, model_name):

    os.makedirs("plots", exist_ok=True)

    probs = model.predict_proba(X_val)[:, 1]

    fpr, tpr, _ = roc_curve(y_val, probs)
    auc = roc_auc_score(y_val, probs)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve ({model_name})")

    plt.legend()

    path = f"plots/{model_name}_roc.png"
    plt.savefig(path)
    plt.close()

    print(f"ROC plot saved at {path}")

    return probs


# -----------------------------
# Calibration table
# -----------------------------
def calibration_table(probs, y_val, model_name):

    os.makedirs("calibration", exist_ok=True)

    thresholds = np.linspace(0.5, 0.95, 20)

    rows = []

    for t in thresholds:

        preds = (probs >= t).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_val, preds).ravel()

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

        rows.append({
            "threshold": t,
            "sensitivity": sensitivity,
            "specificity": specificity
        })

    calib_df = pd.DataFrame(rows)

    path = f"calibration/{model_name}_calibration.csv"
    calib_df.to_csv(path, index=False)

    print(f"Calibration table saved at {path}")


# -----------------------------
# Main
# -----------------------------
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train_csv_files",
        nargs="+",
        required=True,
        help="List of train csv files"
    )

    parser.add_argument(
        "--model",
        choices=["lr", "dt", "rf"],
        required=True
    )

    args = parser.parse_args()

    print("Loading dataset...")
    df = load_train_data(args.train_csv_files)

    print("Splitting dataset...")
    X_train, X_val, y_train, y_val = split_dataset(df)

    print("Training model...")
    best_model, best_auc = train_model(
        args.model, X_train, y_train, X_val, y_val
    )

    model_name = f"{args.model}_model"

    print(f"Best validation AUC: {best_auc:.4f}")

    save_model(best_model, model_name)

    probs = plot_roc(best_model, X_val, y_val, model_name)

    calibration_table(probs, y_val, model_name)


if __name__ == "__main__":
    main()