import os
import re
import pandas as pd
import numpy as np
from tqdm import tqdm
import argparse


def feature_fraction_C(parquet_filepath, split_csvpath):
    """This method will compute the fraction of Cs for different samples"""
    split_df = pd.read_csv(split_csvpath)
    sample_ids = split_df["sampleId"].tolist()

    pq = pd.read_parquet(parquet_filepath)

    # keep only relevant sample columns
    sample_cols = [c for c in pq.columns if c in sample_ids]
    pq = pq[["pattern.hg38"] + sample_cols]

    # compute C fraction for each pattern
    pattern_len = pq["pattern.hg38"].str.len()
    c_count = pq["pattern.hg38"].str.count("C")
    c_frac = c_count / pattern_len

    # bins
    bins = np.linspace(0.0, 1.0, 11)
    bin_ids = np.digitize(c_frac, bins, right=True)

    # region index
    m = re.search(r"class(\d+)", os.path.basename(parquet_filepath))
    reg_idx = int(m.group(1))

    features = []
    for sample in sample_cols:
        counts = pq[sample].values
        total = counts.sum()
        vals = []
        for b in range(1, 11):
            mask = bin_ids == b
            frac = counts[mask].sum() / total if total > 0 else 0
            vals.append(frac)
        features.append(vals)

    col_names = [f"reg{reg_idx}_frac_C_bin{i}" for i in range(1, 11)]
    out_df = pd.DataFrame(features, columns=col_names)
    out_df.insert(0, "sampleId", sample_cols)

    return out_df

def feature_diff_CT(parquet_filepath, split_csvpath):
    split_df = pd.read_csv(split_csvpath)
    sample_ids = split_df["sampleId"].tolist()

    pq = pd.read_parquet(parquet_filepath)

    # keep only relevant columns
    sample_cols = [c for c in pq.columns if c in sample_ids]
    pq = pq[["pattern.hg38"] + sample_cols]

    # compute max(0, (#C - #T)) / len(pattern)
    c_count = pq["pattern.hg38"].str.count("C")
    t_count = pq["pattern.hg38"].str.count("T")
    pat_len = pq["pattern.hg38"].str.len()

    score = np.maximum(0, c_count - t_count) / pat_len

    # 10 bins from 0 → 1
    bins = np.linspace(0, 1, 11)
    bin_ids = pd.cut(score, bins=bins, labels=False, include_lowest=True)

    # region index
    m = re.search(r"class(\d+)", os.path.basename(parquet_filepath))
    reg_idx = int(m.group(1))

    features = []
    for sample in sample_cols:
        counts = pq[sample].values

        vals = []
        for b in range(10):
            mask = bin_ids == b
            frac = counts[mask].sum() / counts.sum() if counts.sum() > 0 else 0
            vals.append(frac)

        features.append(vals)

    col_names = [f"reg{reg_idx}_diff_CT_bin{i+1}" for i in range(10)]
    out_df = pd.DataFrame(features, columns=col_names)
    out_df.insert(0, "sampleId", sample_cols)

    return out_df

def select_features(feature_df, feature_name):
    selected_features = []

    # compute means once
    class_means = feature_df.groupby("class").mean(numeric_only=True)

    mean0 = class_means.loc[0]
    mean1 = class_means.loc[1]

    selected_regions = 0

    for region_no in tqdm(range(1, 8600), desc="processing regions one by one"):
        feature_names = [f"reg{region_no}_{feature_name}_bin{i}" for i in range(1, 11)]

        existing_feats = [f for f in feature_names if f in feature_df.columns]
        if len(existing_feats) != 10:
            continue

        diffs = (mean1[existing_feats] - mean0[existing_feats]).values
        abs_diffs = np.abs(diffs)

        max_idx = np.argmax(abs_diffs)
        max_val = abs_diffs[max_idx]

        other_vals = np.delete(abs_diffs, max_idx)

        if max_val > 3 * other_vals.max():
            selected_features.append(existing_feats[max_idx])
            selected_regions += 1
        

        if region_no % 1000 == 0:
            print(f"{selected_regions} regions  selected out of {region_no}")

    cols = ["sampleId", "class"] + selected_features
    small_feature_df = feature_df[cols].copy()

    return small_feature_df

def aggregrate_feature(feature_fn, parquet_folder, split_csvpath, split_features_file, regions: tuple[int, int] = None):
    split_df = pd.read_csv(split_csvpath)[["sampleId", "class"]]
    files = [f for f in os.listdir(parquet_folder) if f.endswith(".parquet")]

    for f in tqdm(files, desc="Processing region wise files"):
        m = re.search(r"class(\d+)", f)
        if not m:
            continue
        reg_idx = int(m.group(1))

        if regions is not None and not (regions[0] <= reg_idx <= regions[1]):
            continue

        parquet_path = os.path.join(parquet_folder, f)

        feat_df = feature_fn(parquet_path, split_csvpath)

        split_df = split_df.merge(feat_df, on="sampleId", how="left")

    split_df.to_csv(split_features_file, index=False)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--feature", required=True, help="Feature type: fraction_C or diff_CT")
    parser.add_argument("--parquet_folder", required=True)
    parser.add_argument("--split_csvpath", required=True)
    parser.add_argument("--split_features_file", required=True)

    args = parser.parse_args()

    # map feature name to function
    feature_map = {
        "fraction_C": feature_fraction_C,
        "diff_CT": feature_diff_CT
    }

    if args.feature not in feature_map:
        raise ValueError(f"Unknown feature: {args.feature}")

    feature_fn = feature_map[args.feature]

    aggregrate_feature(
        feature_fn=feature_fn,
        parquet_folder=args.parquet_folder,
        split_csvpath=args.split_csvpath,
        split_features_file=args.split_features_file
    )


if __name__ == "__main__":
    main()