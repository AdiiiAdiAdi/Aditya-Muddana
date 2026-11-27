
import argparse
from pathlib import Path

import pandas as pd
import numpy as np

SENSOR_COLUMNS = [
    "temp_c",
    "rh_pct",
    "pressure_hpa",
    "wind_kmh",
    "wind_dir_deg",
    "rain_mm",
    "ghi_wm2",
]

EXPECTED_INTERVAL = "10min"


def inspect_station(file_path):
    df = pd.read_csv(file_path)

    required = ["timestamp_utc"] + SENSOR_COLUMNS
    missing_columns = set(required) - set(df.columns)

    if missing_columns:
        print(f"\n{file_path.name}: Missing columns: {missing_columns}")
        return

    df["timestamp_utc"] = pd.to_datetime(
        df["timestamp_utc"], errors="coerce"
    )

    timestamps = df["timestamp_utc"].dropna().sort_values()

    print("\n" + "=" * 65)
    print(f"STATION: {file_path.stem}")
    print("=" * 65)

    print(f"Total rows: {len(df)}")
    print(f"Invalid timestamps: {df['timestamp_utc'].isna().sum()}")
    print(f"Start: {timestamps.min()}")
    print(f"End: {timestamps.max()}")

    print(
        "Duplicate timestamps:",
        df["timestamp_utc"].duplicated().sum()
    )

    if not timestamps.empty:
        expected = pd.date_range(
            start=timestamps.min(),
            end=timestamps.max(),
            freq=EXPECTED_INTERVAL
        )

        actual = pd.DatetimeIndex(timestamps.unique())

        missing_intervals = expected.difference(actual)

        print("Missing expected intervals:", len(missing_intervals))

    print("\nMISSING VALUES")

    print(df[required].isna().sum().to_string())

    print("\nSENSOR STATISTICS")

    print(
        df[SENSOR_COLUMNS]
        .describe()
        .round(2)
        .to_string()
    )

    print("\nLONGEST CONSECUTIVE FLATLINES")

    for column in SENSOR_COLUMNS:
        values = df[column]

        # Consecutive equal values
        groups = values.ne(values.shift()).cumsum()
        runs = values.groupby(groups).size()

        if runs.empty:
            continue

        longest_group = runs.idxmax()
        longest_run = runs.max()

        run_mask = groups == longest_group
        start = df.loc[run_mask, "timestamp_utc"].iloc[0]
        end = df.loc[run_mask, "timestamp_utc"].iloc[-1]
        value = values.loc[run_mask].iloc[0]

        print(
            f"{column}: {longest_run} readings | "
            f"value={value} | {start} to {end}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Weather station EDA"
    )

    parser.add_argument(
        "data_folder",
        help="Path to folder containing station CSV files"
    )

    args = parser.parse_args()

    data_folder = Path(args.data_folder)

    if not data_folder.is_dir():
        raise SystemExit("Invalid data folder")

    files = sorted(data_folder.glob("S*.csv"))

    if not files:
        raise SystemExit("No station CSV files found")

    print(f"Found {len(files)} station files")

    for file_path in files:
        inspect_station(file_path)


if __name__ == "__main__":
    main()
