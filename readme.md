# cfDNA Cancer Classification using Genomic Regions

## Overview

This project builds a machine learning pipeline to classify **cancer vs control samples** using cfDNA methylation pattern data across genomic regions.

The dataset contains **~8511 genomic regions**, each stored as a `.parquet` file. Each file contains methylation patterns and their counts across patients.

Since directly using all patterns would produce an extremely large feature space, the pipeline performs:

1. **Feature Extraction** from methylation patterns
2. **Region-level Feature Selection**
3. **Model Training**
4. **Threshold Calibration**
5. **Test Evaluation**

The final goal is to build a **non-invasive screening model with high specificity (≥ 98%)**.

---


---

# Feature Engineering

Each genomic region contains many methylation patterns.  
Instead of using patterns directly, we extract summary features.

Two feature types are used:

### 1. Fraction of C

Measures methylation proportion in a pattern:
fraction_C = (#C) / pattern_length

Patterns are grouped into **10 bins between 0 and 1**.

---

### 2. Difference between C and T

Captures methylation imbalance:
diff_CT = (#C − #T)


The value is normalized and binned into **10 bins**.

---

# Feature Selection

Each region generates 10 bins. Not all bins are informative.

For each region:

1. Compute mean feature values for **cancer (class=1)** and **control (class=0)**.
2. Compute absolute difference across bins.
3. Identify the maximum difference.
4. Keep the feature only if
max_diff ≥ 3 × (all other differences)


Feature selection is performed **only on the training dataset**.

Final selected regions:

| Feature | Selected Regions |
|-------|----------------|
Fraction C | **882** |
Diff CT | **706** |

---

# Model Training

Training data is split:
80% training
20% validation


Random seed = **0**

Three models are trained:

- Logistic Regression (`lr`)
- Decision Tree (`dt`)
- Random Forest (`rf`)

---

# Threshold Calibration

For screening applications, we prioritize **high specificity**.

Thresholds from:
0.5 → 0.95 are evaluated.
Final threshold is selected using:
Max Sensitivity
subject to
Specificity ≥ 0.98


---

# How to Run the Code

## 1️⃣ Feature Extraction (Preprocessing)

Run preprocessing separately for each feature type.

Example:

```bash
python preprocessing.py \
    --feature fraction_C \
    --parquet_folder data/class \
    --split_csvpath data/train_split.csv \
    --split_features_file processed/fraction_C_train.csv
```

For diff CT features:
```bash
python preprocessing.py \
    --feature diff_CT \
    --parquet_folder data/class \
    --split_csvpath data/train_split.csv \
    --split_features_file processed/diff_CT_train.csv
```

Arguments:
Argument	Description
feature	fraction_C or diff_CT
parquet_folder	 folder containing region .parquet files
split_csvpath	 CSV containing sampleId and class
split_features_file	output feature CSV

## 2 Train Models
```bash
python train.py \
--train_csv_files "processed/diff_CT_train_small.csv" "processed/fraction_C_train_small.csv" \
--model "rf"
 ```

## 3 Evaluate Models
```bash
python test.py \
--train_csv_files "processed/diff_CT_train_small.csv" "processed/fraction_C_train_small.csv" \
--test_csv_files "processed/diff_CT_test.csv" "processed/fraction_C_test.csv"
```