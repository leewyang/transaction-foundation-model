#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Command-line version of ``01_dataset_baseline.ipynb``.

This script performs the same end-to-end workflow as the notebook:

    1. Download and extract the IBM TabFormer transactions dataset if needed.
    2. Load the raw CSV.
    3. Create temporal train/val/test parquet splits.
    4. Save 100k stratified val/test eval parquets for later notebooks.
    5. Train the XGBoost fraud-detection baseline on 13 raw features.
    6. Save dataset and metric plots to ``data/outputs``.

Examples
--------
Run the full baseline workflow:

    python 01_dataset_baseline.py

Reuse existing train/val/test parquets and rerun only feature prep/training:

    python 01_dataset_baseline.py --reuse-splits

Run a faster smoke test:

    python 01_dataset_baseline.py --reuse-splits --balanced-train-size 10000 --eval-samples 5000 --xgb-n-estimators 20

Force CPU XGBoost:

    python 01_dataset_baseline.py --xgb-device cpu
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import tarfile
import time
from typing import Any
from urllib.request import urlretrieve
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib-cache"))


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DOWNLOAD_URL = (
    "https://ibm.ent.box.com/index.php"
    "?rm=box_download_shared_file"
    "&shared_name=mhrtz6xiknblqznoi9h4f390scoqustt"
    "&file_id=f_770766751708"
)

FEATURE_COLS = [
    "User",
    "Card",
    "Year",
    "Month",
    "Day",
    "Hour",
    "Amount",
    "Use Chip",
    "Merchant Name",
    "Merchant City",
    "Merchant State",
    "Zip",
    "MCC",
]

MCC_INDUSTRY_RANGES = [
    (0, 1499, "Agricultural"),
    (1500, 2999, "Contracted"),
    (3000, 3299, "Airlines"),
    (3300, 3499, "Car Rental"),
    (3500, 3999, "Lodging"),
    (4000, 4799, "Transportation"),
    (4800, 4999, "Utilities"),
    (5000, 5599, "Retail"),
    (5600, 5699, "Clothing"),
    (5700, 7299, "Misc Stores"),
    (7300, 7999, "Business Services"),
    (8000, 8999, "Professional"),
    (9000, 9999, "Government"),
]

XGB_PARAMS_HPO = {
    "n_estimators": 400,
    "max_depth": 8,
    "learning_rate": 0.0023,
    "colsample_bytree": 0.95,
    "min_child_weight": 12,
    "subsample": 0.673,
    "reg_alpha": 0.01,
    "reg_lambda": 0.001,
}


@dataclass
class SplitFrames:
    train: Any
    val: Any
    test: Any


class RawDefaultsHelpFormatter(
    argparse.ArgumentDefaultsHelpFormatter,
    argparse.RawDescriptionHelpFormatter,
):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=RawDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="Repository root. Defaults to the directory containing this file.",
    )
    parser.add_argument(
        "--raw-csv",
        type=Path,
        help="Raw TabFormer CSV path. Defaults to data/TabFormer/raw/card_transaction.v1.csv.",
    )
    parser.add_argument(
        "--transactions-tgz",
        type=Path,
        help="Downloaded TabFormer archive path. Defaults to data/TabFormer/transactions.tgz.",
    )
    parser.add_argument(
        "--download",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Download transactions.tgz if the raw CSV and archive are missing.",
    )
    parser.add_argument(
        "--download-url",
        default=DEFAULT_DOWNLOAD_URL,
        help="TabFormer shared-file download URL.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "cudf", "pandas"),
        default="auto",
        help="DataFrame backend. auto prefers cuDF and falls back to pandas.",
    )
    parser.add_argument(
        "--temporal-split-dir",
        type=Path,
        help="Directory for train/val/test parquet files.",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        help="Directory for plots and metrics JSON.",
    )
    parser.add_argument(
        "--reuse-splits",
        action="store_true",
        help="Load existing temporal split parquets instead of recreating them from the raw CSV.",
    )
    parser.add_argument(
        "--skip-visualizations",
        action="store_true",
        help="Skip dataset and baseline plots.",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Stop after temporal splits, eval subsets, and feature preprocessing.",
    )
    parser.add_argument(
        "--balanced-train-size",
        type=int,
        default=1_000_000,
        help="Total rows for the balanced XGBoost training sample.",
    )
    parser.add_argument(
        "--eval-samples",
        type=int,
        default=100_000,
        help="Rows in each stratified validation/test evaluation sample.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed used for sampling and XGBoost.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Temporal split ratio for the training boundary.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Temporal split ratio for the validation window.",
    )
    parser.add_argument(
        "--xgb-device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="XGBoost device. auto uses CUDA when torch reports a GPU.",
    )
    parser.add_argument(
        "--xgb-n-estimators",
        type=int,
        help="Override the notebook's XGBoost n_estimators, useful for smoke tests.",
    )
    return parser.parse_args()


def resolve_path(path: Path, project_root: Path) -> Path:
    if path.is_absolute():
        return path
    return project_root / path


def default_raw_csv(project_root: Path) -> Path:
    return project_root / "data" / "TabFormer" / "raw" / "card_transaction.v1.csv"


def default_tgz_path(project_root: Path) -> Path:
    return project_root / "data" / "TabFormer" / "transactions.tgz"


def default_temporal_split_dir(project_root: Path) -> Path:
    return project_root / "data" / "TabFormer" / "temporal_split"


def default_outputs_dir(project_root: Path) -> Path:
    return project_root / "data" / "outputs"


def set_random_seeds(random_state: int) -> None:
    import numpy as np

    random.seed(random_state)
    np.random.seed(random_state)
    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(random_state)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_state)


def import_dataframe_backend(name: str):
    if name in ("auto", "cudf"):
        try:
            import cudf

            return "cudf", cudf
        except ImportError as exc:
            if name == "cudf":
                raise SystemExit(
                    "cuDF was requested but is not installed. Run this in the "
                    "NeMo/RAPIDS container from README.md, or use --backend pandas."
                ) from exc

    import pandas as pd

    return "pandas", pd


def to_pandas_frame(frame):
    if hasattr(frame, "to_pandas"):
        return frame.to_pandas()
    return frame


def to_pandas_series(series):
    if hasattr(series, "to_pandas"):
        return series.to_pandas()
    return series


def concat_frames(frames: list[Any], backend_name: str, backend_module):
    if backend_name == "cudf":
        return backend_module.concat(frames, ignore_index=True)
    return backend_module.concat(frames, ignore_index=True)


def safe_extract_tar(tar: tarfile.TarFile, destination: Path) -> None:
    destination = destination.resolve()
    for member in tar.getmembers():
        member_path = (destination / member.name).resolve()
        if member_path != destination and destination not in member_path.parents:
            raise RuntimeError(f"Blocked unsafe archive member: {member.name}")
    tar.extractall(path=destination)


def ensure_dataset(raw_csv: Path, tgz_path: Path, download: bool, download_url: str) -> None:
    raw_csv.parent.mkdir(parents=True, exist_ok=True)
    tgz_path.parent.mkdir(parents=True, exist_ok=True)

    if raw_csv.exists():
        print(f"Dataset ready: {raw_csv.resolve()}")
        return

    if not tgz_path.exists():
        if not download:
            raise SystemExit(
                f"Raw CSV not found: {raw_csv}\n"
                f"Archive not found: {tgz_path}\n"
                "Run with --download or place the dataset at the expected path."
            )
        print("Downloading transactions.tgz from IBM Box...")
        urlretrieve(download_url, tgz_path)

    print("Extracting transactions.tgz...")
    with tarfile.open(tgz_path, "r:gz") as tar:
        safe_extract_tar(tar, raw_csv.parent)

    if not raw_csv.exists():
        raise SystemExit(f"Extraction completed, but raw CSV was not found: {raw_csv}")

    print(f"Dataset ready: {raw_csv.resolve()}")


def read_csv(path: Path, backend_module):
    return backend_module.read_csv(str(path))


def read_parquet(path: Path, backend_module):
    return backend_module.read_parquet(str(path))


def add_date_column(frame, backend_name: str, backend_module) -> None:
    if backend_name == "cudf":
        year_str = frame["Year"].astype(str)
        month_str = frame["Month"].astype(str).str.zfill(2)
        day_str = frame["Day"].astype(str).str.zfill(2)
        date_str = year_str + "-" + month_str + "-" + day_str
        frame["date"] = backend_module.to_datetime(date_str, format="%Y-%m-%d")
    else:
        frame["date"] = backend_module.to_datetime(
            {
                "year": frame["Year"].astype(int),
                "month": frame["Month"].astype(int),
                "day": frame["Day"].astype(int),
            }
        )


def find_cutoff_date(frame, target_ratio: float):
    daily_counts = frame.groupby("date").size().reset_index(name="count")
    daily_counts = daily_counts.sort_values("date")
    daily_counts["cumulative"] = daily_counts["count"].cumsum()

    if hasattr(daily_counts, "to_pandas"):
        daily_counts = daily_counts.to_pandas()

    total = int(daily_counts["cumulative"].iloc[-1])
    target = total * target_ratio
    return daily_counts.loc[daily_counts["cumulative"] >= target, "date"].iloc[0]


def fraud_binary(series):
    series_str = series.astype(str)
    return ((series_str == "Yes") | (series_str == "1")).astype(int)


def fraud_yes_mask(series):
    return series.astype(str).str.lower().eq("yes")


def split_stats(frame) -> tuple[int, int, float]:
    n_rows = len(frame)
    n_fraud = int(fraud_yes_mask(frame["Is Fraud?"]).sum())
    return n_rows, n_fraud, n_fraud / n_rows * 100


def print_split_stats(frames: SplitFrames) -> None:
    total = len(frames.train) + len(frames.val) + len(frames.test)
    print(f"{'Split':<8} {'Rows':>12} {'%':>7} {'Fraud':>8} {'Fraud Rate':>12}")
    print("-" * 52)
    for name, frame in [("Train", frames.train), ("Val", frames.val), ("Test", frames.test)]:
        n_rows, n_fraud, rate = split_stats(frame)
        print(f"{name:<8} {n_rows:>12,} {n_rows / total * 100:>6.2f}% {n_fraud:>8,} {rate:>11.4f}%")
    print("-" * 52)
    print(f"{'Total':<8} {total:>12,}")


def create_temporal_splits(
    raw_csv: Path,
    temporal_split_dir: Path,
    backend_name: str,
    backend_module,
    train_ratio: float,
    val_ratio: float,
) -> tuple[SplitFrames, Any, Any]:
    print("Loading raw TabFormer dataset...")
    t0 = time.time()
    raw_frame = read_csv(raw_csv, backend_module)
    load_time = time.time() - t0

    raw_frame.columns = [c.strip() for c in raw_frame.columns]
    print(f"{backend_name} load time: {load_time:.2f}s")
    print(f"Shape: {raw_frame.shape[0]:,} rows x {raw_frame.shape[1]} columns")
    print(f"Columns: {list(raw_frame.columns)}")

    print("Dataset Summary:")
    print(f"  Rows:    {len(raw_frame):,}")
    print(f"  Columns: {raw_frame.shape[1]}")
    print(f"  Users:   {raw_frame['User'].nunique():,}")

    fraud_counts = to_pandas_series(raw_frame["Is Fraud?"].value_counts())
    total_fraud = int(fraud_counts.get("Yes", 0))
    fraud_rate = total_fraud / len(raw_frame)
    years = to_pandas_series(raw_frame["Year"])
    print(f"  Fraud:   {total_fraud:,} / {len(raw_frame):,} ({fraud_rate:.4%})")
    print(f"  Years:   {years.min()} to {years.max()}")

    print("Creating date column for temporal splitting...")
    t0 = time.time()
    add_date_column(raw_frame, backend_name, backend_module)
    print(f"{backend_name} date creation: {time.time() - t0:.2f}s")

    train_cutoff = find_cutoff_date(raw_frame, train_ratio)
    test_cutoff = find_cutoff_date(raw_frame, train_ratio + val_ratio)

    print(f"Train/Val cutoff: {train_cutoff.strftime('%Y-%m-%d')}")
    print(f"Val/Test cutoff:  {test_cutoff.strftime('%Y-%m-%d')}")

    import numpy as np

    train_mask = raw_frame["date"] < np.datetime64(train_cutoff)
    val_mask = (raw_frame["date"] >= np.datetime64(train_cutoff)) & (
        raw_frame["date"] < np.datetime64(test_cutoff)
    )
    test_mask = raw_frame["date"] >= np.datetime64(test_cutoff)

    frames = SplitFrames(
        train=raw_frame[train_mask].drop(columns=["date"]).reset_index(drop=True),
        val=raw_frame[val_mask].drop(columns=["date"]).reset_index(drop=True),
        test=raw_frame[test_mask].drop(columns=["date"]).reset_index(drop=True),
    )
    del raw_frame

    print_split_stats(frames)
    save_temporal_splits(frames, temporal_split_dir)
    return frames, train_cutoff, test_cutoff


def load_temporal_splits(temporal_split_dir: Path, backend_module) -> SplitFrames:
    required = [
        temporal_split_dir / "train.parquet",
        temporal_split_dir / "val.parquet",
        temporal_split_dir / "test.parquet",
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        formatted = "\n".join(f"  {path}" for path in missing)
        raise SystemExit(f"Missing temporal split parquet file(s):\n{formatted}")

    print("Loading existing temporal split parquets...")
    t0 = time.time()
    frames = SplitFrames(
        train=read_parquet(temporal_split_dir / "train.parquet", backend_module),
        val=read_parquet(temporal_split_dir / "val.parquet", backend_module),
        test=read_parquet(temporal_split_dir / "test.parquet", backend_module),
    )
    print(f"Temporal split load time: {time.time() - t0:.2f}s")
    print_split_stats(frames)
    return frames


def save_temporal_splits(frames: SplitFrames, temporal_split_dir: Path) -> None:
    temporal_split_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for name, frame in [("train", frames.train), ("val", frames.val), ("test", frames.test)]:
        path = temporal_split_dir / f"{name}.parquet"
        frame.to_parquet(str(path), index=False)
        print(f"Saved: {path} ({len(frame):,} rows)")
    print(f"\nParquet write time: {time.time() - t0:.2f}s")
    print("Temporal splits saved for reuse by downstream notebooks.")


def mcc_label(code) -> str:
    code = int(code)
    for lo, hi, name in MCC_INDUSTRY_RANGES:
        if lo <= code <= hi:
            return f"{name} ({code})"
    return str(code)


def save_dataset_visualization(
    frames: SplitFrames,
    outputs_dir: Path,
    backend_name: str,
    backend_module,
    train_cutoff=None,
    test_cutoff=None,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    try:
        import seaborn as sns

        sns.set_theme(style="whitegrid")
    except ImportError:
        pass

    outputs_dir.mkdir(parents=True, exist_ok=True)
    output_path = outputs_dir / "nb01_dataset_exploration.png"

    all_frame = concat_frames([frames.train, frames.val, frames.test], backend_name, backend_module)

    fig, axes = plt.subplots(2, 2, figsize=(18, 10))

    ax1 = axes[0, 0]
    fraud_counts_pd = to_pandas_series(frames.train["Is Fraud?"].value_counts())
    colors = ["#2ca02c", "#d62728"]
    bars = ax1.bar(fraud_counts_pd.index.astype(str), fraud_counts_pd.values, color=colors, edgecolor="black")
    ax1.set_title("Fraud Distribution (Training Set)", fontsize=13, fontweight="bold")
    for bar, val in zip(bars, fraud_counts_pd.values):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(val):,}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    ax1.set_yscale("log")
    ax1.set_ylabel("Transaction Count (log scale)")

    ax2 = axes[1, 0]
    txn_per_user = to_pandas_series(frames.train.groupby("User")["User"].count()).values
    ax2.hist(txn_per_user, bins=50, color="#1f77b4", edgecolor="black", alpha=0.85)
    median_txns = int(to_pandas_series(frames.train.groupby("User")["User"].count()).median())
    ax2.set_title("Transactions per User (Training Set)", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Number of Transactions")
    ax2.set_ylabel("Number of Users")
    ax2.axvline(x=median_txns, color="red", linestyle="--", linewidth=1.5, label=f"Median: {median_txns:,}")
    ax2.legend(fontsize=10)

    ax3 = axes[1, 1]
    all_frame["_year"] = all_frame["Year"].astype(int)
    all_frame["_month"] = all_frame["Month"].astype(int)
    monthly = all_frame.groupby(["_year", "_month"]).size().reset_index(name="count")
    monthly["period"] = monthly["_year"].astype(str) + "-" + monthly["_month"].astype(str).str.zfill(2)
    monthly = to_pandas_frame(monthly.sort_values("period").reset_index(drop=True))

    ax3.plot(range(len(monthly)), monthly["count"].values, color="#ff7f0e", linewidth=1.5)
    if train_cutoff is not None and test_cutoff is not None:
        train_cutoff_period = f"{train_cutoff.year}-{train_cutoff.month:02d}"
        test_cutoff_period = f"{test_cutoff.year}-{test_cutoff.month:02d}"
        tc_idx = monthly.index[monthly["period"] == train_cutoff_period]
        vc_idx = monthly.index[monthly["period"] == test_cutoff_period]
        tc_x = tc_idx[0] if len(tc_idx) > 0 else None
        vc_x = vc_idx[0] if len(vc_idx) > 0 else None

        if tc_x is not None:
            ax3.axvline(x=tc_x, color="blue", linestyle="--", linewidth=2, alpha=0.8)
            ax3.text(tc_x, ax3.get_ylim()[1] * 0.95, " Train/Val", color="blue", fontsize=9, fontweight="bold", va="top")
        if vc_x is not None:
            ax3.axvline(x=vc_x, color="red", linestyle="--", linewidth=2, alpha=0.8)
            ax3.text(vc_x, ax3.get_ylim()[1] * 0.85, " Val/Test", color="red", fontsize=9, fontweight="bold", va="top")
        if tc_x is not None and vc_x is not None:
            ax3.axvspan(0, tc_x, alpha=0.07, color="green", label="Train")
            ax3.axvspan(tc_x, vc_x, alpha=0.07, color="blue", label="Val")
            ax3.axvspan(vc_x, len(monthly) - 1, alpha=0.07, color="red", label="Test")
            ax3.legend(loc="upper left", fontsize=9)

    tick_positions = range(0, len(monthly), 12)
    tick_labels = [monthly["period"].iloc[i] for i in tick_positions]
    ax3.set_xticks(list(tick_positions))
    ax3.set_xticklabels(tick_labels, rotation=45)
    ax3.set_title("Transactions Over Time (with Temporal Splits)", fontsize=13, fontweight="bold")
    ax3.set_ylabel("Monthly Transaction Count")
    ax3.set_xlabel("Year-Month")

    ax4 = axes[0, 1]
    fraud_flag = fraud_yes_mask(frames.train["Is Fraud?"]).astype("int32")
    mcc_fraud_sum = fraud_flag.groupby(frames.train["MCC"]).sum()
    mcc_total = fraud_flag.groupby(frames.train["MCC"]).count()
    mcc_fraud_rate = mcc_fraud_sum / mcc_total * 100

    min_txns = 500
    top_mccs = mcc_fraud_rate[mcc_total >= min_txns].sort_values(ascending=False).head(15)
    top_mccs = to_pandas_series(top_mccs)
    labels = [mcc_label(code) for code in top_mccs.index.values]
    rates = top_mccs.values
    bar_colors = ["#d62728" if rate > 1.0 else "#ff7f0e" for rate in rates]
    bars = ax4.barh(range(len(labels)), rates, color=bar_colors, edgecolor="black", alpha=0.85)
    ax4.set_yticks(range(len(labels)))
    ax4.set_yticklabels(labels, fontsize=9)
    ax4.invert_yaxis()
    ax4.set_xlabel("Fraud Rate (%)")
    ax4.set_title(f"Fraud Rate by Top MCC (min {min_txns} txns)", fontsize=13, fontweight="bold")
    for bar, rate in zip(bars, rates):
        ax4.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2, f"{rate:.2f}%", va="center", fontsize=9)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved dataset visualization: {output_path}")
    return output_path


def feature_engineer(frames: SplitFrames) -> None:
    print("Feature engineering...")
    t0 = time.time()
    for frame in [frames.train, frames.val, frames.test]:
        frame["Hour"] = frame["Time"].astype(str).str.split(":", n=1, expand=True)[0].astype(int)
        frame["Amount"] = (
            frame["Amount"]
            .astype(str)
            .str.replace("$", "", regex=False)
            .str.replace(",", "", regex=False)
            .astype(float)
        )
        frame["_target"] = fraud_binary(frame["Is Fraud?"])
    print(f"Feature engineering time: {time.time() - t0:.2f}s")


def print_feature_summary(train_df, val_df, test_df) -> None:
    print("\n13-dimensional feature set:")
    for i, col in enumerate(FEATURE_COLS):
        dtype = train_df[col].dtype
        nunique = train_df[col].nunique()
        print(f"  {i + 1:2d}. {col:<20s} dtype={str(dtype):<10s} unique={nunique:,}")

    print("\nTarget distribution:")
    for name, df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        print(f"  {name}: {df['_target'].sum():,} fraud / {len(df):,} total ({df['_target'].mean():.4%})")

    print("\nSample preprocessed rows:")
    print(train_df[FEATURE_COLS + ["_target"]].head(3).to_string(index=False))


def create_balanced_train_sample(
    df,
    feature_cols: list[str],
    target_col: str = "_target",
    total_samples: int = 1_000_000,
    random_state: int = 42,
):
    import numpy as np

    np.random.seed(random_state)
    fraud_idx = df.index[df[target_col] == 1].tolist()
    normal_idx = df.index[df[target_col] == 0].tolist()

    n_fraud = min(len(fraud_idx), int(total_samples * 0.1))
    n_normal = min(len(normal_idx), total_samples - n_fraud)

    sampled_fraud = np.random.choice(fraud_idx, n_fraud, replace=False)
    sampled_normal = np.random.choice(normal_idx, n_normal, replace=False)
    sampled_idx = np.concatenate([sampled_fraud, sampled_normal])
    np.random.shuffle(sampled_idx)

    sampled_df = df.loc[sampled_idx]
    x_values = sampled_df[feature_cols].reset_index(drop=True)
    y_values = sampled_df[target_col].values
    return x_values, y_values


def stratified_subsample(df, feature_cols: list[str], target_col: str, n_samples: int, random_state: int):
    from sklearn.model_selection import train_test_split

    if n_samples >= len(df):
        x_sub = df[feature_cols]
        y_sub = df[target_col]
    else:
        _, x_sub, _, y_sub = train_test_split(
            df[feature_cols],
            df[target_col],
            test_size=n_samples,
            stratify=df[target_col],
            random_state=random_state,
        )
    return x_sub, y_sub.values


def create_training_and_eval_datasets(
    train_df,
    val_df,
    test_df,
    temporal_split_dir: Path,
    balanced_train_size: int,
    eval_samples: int,
    random_state: int,
):
    print(f"Creating {balanced_train_size:,} balanced training sample (all fraud + sampled normal)...")
    x_train, y_train = create_balanced_train_sample(
        train_df,
        FEATURE_COLS,
        total_samples=balanced_train_size,
        random_state=random_state,
    )
    print(f"  Train: {x_train.shape}, Fraud: {y_train.sum():,} ({y_train.mean():.4%})")

    print(f"\nCreating {eval_samples:,}-sample stratified eval subsets (preserving fraud rate)...")
    x_val, y_val = stratified_subsample(val_df, FEATURE_COLS, "_target", eval_samples, random_state)
    x_test, y_test = stratified_subsample(test_df, FEATURE_COLS, "_target", eval_samples, random_state)

    print(f"  Val:  {x_val.shape}, Fraud: {y_val.sum():,} ({y_val.mean():.4%})")
    print(f"  Test: {x_test.shape}, Fraud: {y_test.sum():,} ({y_test.mean():.4%})")

    save_eval_subsets(temporal_split_dir, "val_eval", x_val.index)
    save_eval_subsets(temporal_split_dir, "test_eval", x_test.index)

    print("\nFull train/val/test parquets are unchanged for downstream model training.")
    print("Saved val_eval/test_eval parquets for NB04-NB05 faster evaluation workflow.")
    return x_train, y_train, x_val, y_val, x_test, y_test


def save_eval_subsets(temporal_split_dir: Path, split_name: str, subset_idx) -> None:
    import pandas as pd

    base_split = split_name.split("_")[0]
    raw_full = pd.read_parquet(temporal_split_dir / f"{base_split}.parquet")
    subset_raw = raw_full.iloc[subset_idx].reset_index(drop=True)
    out_path = temporal_split_dir / f"{split_name}.parquet"
    subset_raw.to_parquet(out_path, index=False)
    fraud_vals = subset_raw["Is Fraud?"].astype(str).str.lower().eq("yes")
    print(
        f"Saved {split_name}: {len(subset_raw):,} rows -> {out_path.name} "
        f"(fraud {fraud_vals.sum():,}, {fraud_vals.mean():.4%})"
    )


def encode_features(x_train, x_val, x_test):
    from sklearn.compose import make_column_selector, make_column_transformer
    from sklearn.preprocessing import OrdinalEncoder

    print("Encoding categorical features for XGBoost...")
    preprocessor = make_column_transformer(
        (
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
            make_column_selector(dtype_include=["object", "category"]),
        ),
        remainder="passthrough",
    )

    x_train_enc = preprocessor.fit_transform(x_train)
    x_val_enc = preprocessor.transform(x_val)
    x_test_enc = preprocessor.transform(x_test)

    print("Encoded shapes:")
    print(f"  Train: {x_train_enc.shape}")
    print(f"  Val:   {x_val_enc.shape}")
    print(f"  Test:  {x_test_enc.shape}")
    return x_train_enc, x_val_enc, x_test_enc


def detect_gpu() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


def resolve_xgb_device(requested_device: str) -> str:
    if requested_device == "cpu":
        return "cpu"
    if requested_device == "cuda":
        return "cuda"
    return "cuda" if detect_gpu() else "cpu"


def report_environment(backend_name: str, backend_module, xgb_device: str) -> None:
    backend_version = getattr(backend_module, "__version__", "unknown")
    print(f"{backend_name} version: {backend_version}")
    try:
        import xgboost as xgb

        print(f"XGBoost version: {xgb.__version__}")
    except ImportError:
        print("XGBoost version: not installed")

    try:
        import torch
    except ImportError:
        print("PyTorch version: not installed")
        print(f"XGBoost device: {xgb_device}")
        return

    print(f"PyTorch version: {torch.__version__}")
    print(f"GPU available:   {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU 0:           {props.name}, {props.total_memory / 1e9:.1f} GB")
    print(f"XGBoost device: {xgb_device}")


def train_xgb(
    x_train,
    y_train,
    x_val,
    y_val,
    x_test,
    y_test,
    params: dict[str, Any],
    xgb_device: str,
    name: str = "Model",
):
    import xgboost as xgb
    from sklearn.metrics import average_precision_score, roc_auc_score

    print(f"\nTraining {name}...")
    print(f"  Features: {x_train.shape[1]}d | Samples: {x_train.shape[0]:,}")
    t0 = time.time()
    clf = xgb.XGBClassifier(
        **params,
        scale_pos_weight=1.0,
        tree_method="hist",
        device=xgb_device,
        early_stopping_rounds=20,
        eval_metric="auc",
    )
    clf.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
    train_time = time.time() - t0

    val_preds = clf.predict_proba(x_val)[:, 1]
    val_auc = roc_auc_score(y_val, val_preds)
    val_ap = average_precision_score(y_val, val_preds)

    test_preds = clf.predict_proba(x_test)[:, 1]
    test_auc = roc_auc_score(y_test, test_preds)
    test_ap = average_precision_score(y_test, test_preds)

    best_iteration = getattr(clf, "best_iteration", None)
    print(f"  Train time: {train_time:.1f}s (best_iteration={best_iteration})")
    print(f"  Val  ROC-AUC: {val_auc:.4f} | AP: {val_ap:.4f}")
    print(f"  Test ROC-AUC: {test_auc:.4f} | AP: {test_ap:.4f}")

    return clf, {
        "val_auc": float(val_auc),
        "val_ap": float(val_ap),
        "test_auc": float(test_auc),
        "test_ap": float(test_ap),
        "train_time_seconds": float(train_time),
        "best_iteration": int(best_iteration) if best_iteration is not None else None,
    }


def save_baseline_metrics_plot(metrics: dict[str, float], outputs_dir: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outputs_dir.mkdir(parents=True, exist_ok=True)
    output_path = outputs_dir / "nb01_xgb_baseline_metrics.png"

    test_auc = metrics["test_auc"]
    test_ap = metrics["test_ap"]

    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ["Test AUROC", "Test AUPRC"]
    values = [test_auc, test_ap]
    colors = ["#1f77b4", "#ff7f0e"]

    bars = ax.bar(labels, values, color=colors, edgecolor="black", linewidth=1)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.01,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("NB01 XGBoost Baseline Metrics (Test Set)")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved baseline metrics plot: {output_path}")
    return output_path


def save_metrics_json(metrics: dict[str, float], params: dict[str, Any], outputs_dir: Path) -> Path:
    outputs_dir.mkdir(parents=True, exist_ok=True)
    output_path = outputs_dir / "nb01_xgb_baseline_metrics.json"
    payload = {
        "metrics": metrics,
        "xgb_params": params,
        "feature_cols": FEATURE_COLS,
    }
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    print(f"Saved metrics JSON: {output_path}")
    return output_path


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    raw_csv = resolve_path(args.raw_csv, project_root) if args.raw_csv else default_raw_csv(project_root)
    tgz_path = (
        resolve_path(args.transactions_tgz, project_root)
        if args.transactions_tgz
        else default_tgz_path(project_root)
    )
    temporal_split_dir = (
        resolve_path(args.temporal_split_dir, project_root)
        if args.temporal_split_dir
        else default_temporal_split_dir(project_root)
    )
    outputs_dir = (
        resolve_path(args.outputs_dir, project_root)
        if args.outputs_dir
        else default_outputs_dir(project_root)
    )

    if args.balanced_train_size <= 0:
        raise SystemExit("--balanced-train-size must be positive")
    if args.eval_samples <= 0:
        raise SystemExit("--eval-samples must be positive")
    if args.xgb_n_estimators is not None and args.xgb_n_estimators <= 0:
        raise SystemExit("--xgb-n-estimators must be positive")
    if not (0 < args.train_ratio < 1):
        raise SystemExit("--train-ratio must be between 0 and 1")
    if not (0 < args.val_ratio < 1):
        raise SystemExit("--val-ratio must be between 0 and 1")
    if args.train_ratio + args.val_ratio >= 1:
        raise SystemExit("--train-ratio + --val-ratio must be less than 1")

    backend_name, backend_module = import_dataframe_backend(args.backend)
    xgb_device = resolve_xgb_device(args.xgb_device)
    set_random_seeds(args.random_state)

    print(f"Project Root       : {project_root}")
    print(f"Raw CSV            : {raw_csv}")
    print(f"Temporal Split Dir : {temporal_split_dir}")
    print(f"Outputs Dir        : {outputs_dir}")
    print(f"Features           : {len(FEATURE_COLS)}d - {FEATURE_COLS}")
    report_environment(backend_name, backend_module, xgb_device)

    if args.reuse_splits:
        frames = load_temporal_splits(temporal_split_dir, backend_module)
        train_cutoff = None
        test_cutoff = None
    else:
        ensure_dataset(raw_csv, tgz_path, args.download, args.download_url)
        frames, train_cutoff, test_cutoff = create_temporal_splits(
            raw_csv=raw_csv,
            temporal_split_dir=temporal_split_dir,
            backend_name=backend_name,
            backend_module=backend_module,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
        )

    if not args.skip_visualizations:
        save_dataset_visualization(
            frames=frames,
            outputs_dir=outputs_dir,
            backend_name=backend_name,
            backend_module=backend_module,
            train_cutoff=train_cutoff,
            test_cutoff=test_cutoff,
        )

    feature_engineer(frames)

    print("Converting to pandas for downstream modeling...")
    t0 = time.time()
    train_df = to_pandas_frame(frames.train)
    val_df = to_pandas_frame(frames.val)
    test_df = to_pandas_frame(frames.test)
    print(f"DataFrame -> pandas conversion: {time.time() - t0:.2f}s")
    del frames

    print_feature_summary(train_df, val_df, test_df)

    x_train, y_train, x_val, y_val, x_test, y_test = create_training_and_eval_datasets(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        temporal_split_dir=temporal_split_dir,
        balanced_train_size=args.balanced_train_size,
        eval_samples=args.eval_samples,
        random_state=args.random_state,
    )

    if args.skip_training:
        print("Skipping XGBoost training because --skip-training was set.")
        return

    x_train_enc, x_val_enc, x_test_enc = encode_features(x_train, x_val, x_test)

    xgb_params = dict(XGB_PARAMS_HPO)
    xgb_params["random_state"] = args.random_state
    if args.xgb_n_estimators is not None:
        xgb_params["n_estimators"] = args.xgb_n_estimators

    print("Using HPO-tuned parameters for 1M balanced training:")
    print(f"  {xgb_params}")

    _, metrics = train_xgb(
        x_train_enc,
        y_train,
        x_val_enc,
        y_val,
        x_test_enc,
        y_test,
        params=xgb_params,
        xgb_device=xgb_device,
        name="XGBoost Baseline (13d raw features, balanced training, HPO)",
    )

    if not args.skip_visualizations:
        save_baseline_metrics_plot(metrics, outputs_dir)
    save_metrics_json(metrics, xgb_params, outputs_dir)

    print(f"Current run -> Test AUPRC: {metrics['test_ap']:.4f}")
    print(f"Current run -> Test AUROC: {metrics['test_auc']:.4f}")


if __name__ == "__main__":
    main()
