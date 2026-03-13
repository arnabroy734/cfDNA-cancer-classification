import os
import argparse
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import confusion_matrix


# -------------------------------------------------
# Load and merge train feature files
# -------------------------------------------------
def load_train_features(train_csv_files):

    dfs = [pd.read_csv(f, index_col=0) for f in train_csv_files]

    train_df = dfs[0]
    for df in dfs[1:]:
        train_df = train_df.merge(df, on=["sampleId", "class"], how="inner")

    return train_df


# -------------------------------------------------
# Load test dataset
# -------------------------------------------------
def load_test_data(test_csv_files):

    dfs = [pd.read_csv(f) for f in test_csv_files]

    test_df = dfs[0]
    for df in dfs[1:]:
        test_df = test_df.merge(df, on=["sampleId", "class"], how="inner")

    return test_df


# -------------------------------------------------
# Extract features only
# -------------------------------------------------
def extract_features(df):

    feature_cols = [c for c in df.columns if c not in ["sampleId", "class"]]
    return df[feature_cols], df["class"]


# -------------------------------------------------
# Select threshold from calibration file
# -------------------------------------------------
def choose_threshold(calibration_file):

    calib_df = pd.read_csv(calibration_file)

    filtered = calib_df[calib_df["specificity"] >= 0.98]

    if len(filtered) == 0:
        return None

    best_row = filtered.sort_values("sensitivity", ascending=False).iloc[0]

    return best_row["threshold"], best_row["specificity"], best_row["sensitivity"]


# -------------------------------------------------
# Evaluate on test dataset
# -------------------------------------------------
def evaluate_model(model, X_test, y_test, threshold):

    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    return sensitivity, specificity


# -------------------------------------------------
# Main evaluation pipeline
# -------------------------------------------------
def run_evaluation(train_csv_files, test_csv_files):

    train_df = load_train_features(train_csv_files)
    test_df = load_test_data(test_csv_files)

    train_feature_cols = [c for c in train_df.columns if c not in ["sampleId", "class"]]

    test_df = test_df[["sampleId", "class"] + train_feature_cols]

    X_test, y_test = extract_features(test_df)

    results = []

    for calib_file in os.listdir("calibration"):

        if not calib_file.endswith(".csv"):
            continue

        calib_path = os.path.join("calibration", calib_file)

        threshold_data = choose_threshold(calib_path)

        if threshold_data is None:
            continue

        threshold, val_spec, val_sens = threshold_data

        model_name = calib_file.replace("_calibration.csv", "")
        model_path = os.path.join("models", f"{model_name}.pkl")

        if not os.path.exists(model_path):
            continue

        model = joblib.load(model_path)

        test_sens, test_spec = evaluate_model(model, X_test, y_test, threshold)

        results.append({
            "Model Name": model_name,
            "Best Threshold": threshold,
            "Validation Specificity": val_spec,
            "Validation Sensitivity": val_sens,
            "Test Specificity": test_spec,
            "Test Sensitivity": test_sens
        })

    results_df = pd.DataFrame(results)

    os.makedirs("evaluation", exist_ok=True)
    results_df.to_csv("evaluation/test_results.csv", index=False)

    print("Evaluation results saved to evaluation/test_results.csv")


# -------------------------------------------------
# Main
# -------------------------------------------------
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train_csv_files",
        nargs="+",
        required=True,
        help="List of train csv files"
    )

    parser.add_argument(
        "--test_csv_files",
        nargs="+",
        required=True,
        help="List of test csv files"
    )

    args = parser.parse_args()
    run_evaluation(args.train_csv_files, args.test_csv_files)


if __name__ == "__main__":
    main()