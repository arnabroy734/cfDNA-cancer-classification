import pandas as pd

def process_splits(in_filepath, out_filepath, parquet_filepath):
    # Read csv
    df = pd.read_csv(in_filepath)

    # Transform sampleId: Run0049_ED-14-0195-DNS -> ED-14-0195-DNS_Run0049
    df["sampleId"] = df["sampleId"].apply(lambda x: f"{x.split('_')[1]}_{x.split('_')[0]}")

    # Convert type -> 0/1
    df["stage"] = (df["type"] != "control").astype(int)

    # Keep only needed columns
    df = df[["sampleId", "stage"]]

    # Read parquet
    pq = pd.read_parquet(parquet_filepath)

    # Ignore pattern.hg38 column if present
    if "pattern.hg38" in pq.columns:
        pq = pq.drop(columns=["pattern.hg38"])

    # Keep only sampleIds present in parquet columns
    valid_samples = set(pq.columns)
    df = df[df["sampleId"].isin(valid_samples)]

    # Rename stage -> class
    df = df.rename(columns={"stage": "class"})

    # Save
    df.to_csv(out_filepath, index=False)