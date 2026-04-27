# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ray Data alternative for financial transaction preprocessing and corpus build.

This module is intentionally additive: it does not modify or depend on the
existing cuDF notebook flow. It reproduces the same high-level contract:

1. Read a transaction parquet split.
2. Normalize and preprocess transaction fields.
3. Group transactions by account keys (default: user + card).
4. Tokenize each transaction into the same 12-token baseline format.
5. Chunk each account history into decoder corpus lines:
   ``<bos> txn1 <sep> txn2 ... <eos>``.

The default Ray path runs preprocessing on CPU with pandas. The cuDF
preprocessing path remains available by setting ``preprocess_num_gpus`` above
zero. The current implementation supports the repository's default
``amount_strategy="fixed"`` path used in notebook 02.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd


KNOWN_MCCS = {
    -1, 1711, 3000, 3001, 3005, 3006, 3007, 3008, 3009, 3058, 3066,
    3075, 3132, 3144, 3174, 3256, 3260, 3359, 3387, 3389, 3390, 3393,
    3395, 3405, 3504, 3509, 3596, 3640, 3684, 3722, 3730, 3771, 3775,
    3780, 4111, 4112, 4121, 4131, 4214, 4411, 4511, 4722, 4784, 4814,
    4829, 4899, 4900, 5045, 5094, 5192, 5193, 5211, 5251, 5261, 5300,
    5310, 5311, 5411, 5499, 5533, 5541, 5621, 5651, 5655, 5661, 5712,
    5719, 5722, 5732, 5733, 5812, 5813, 5814, 5815, 5816, 5912, 5921,
    5932, 5941, 5942, 5947, 5970, 5977, 6300, 7011, 7210, 7230, 7276,
    7349, 7393, 7531, 7538, 7542, 7549, 7801, 7802, 7832, 7922, 7995,
    7996, 8011, 8021, 8041, 8043, 8049, 8062, 8099, 8111, 8931, 9402,
}

INDUSTRY_RANGES = [
    (0, 1499, "AGRICULTURAL"),
    (1500, 2999, "CONTRACTED"),
    (3000, 3299, "AIRLINES"),
    (3300, 3499, "CAR_RENTAL"),
    (3500, 3999, "LODGING"),
    (4000, 4799, "TRANSPORTATION"),
    (4800, 4999, "UTILITIES"),
    (5000, 5599, "RETAIL"),
    (5600, 5699, "CLOTHING"),
    (5700, 7299, "MISC_STORES"),
    (7300, 7999, "BUSINESS"),
    (8000, 8999, "PROFESSIONAL"),
    (9000, 9999, "GOVERNMENT"),
]

CHIP_MAPPING = {
    "SWIPE TRANSACTION": "SWIPE",
    "CHIP TRANSACTION": "CHIP",
    "ONLINE TRANSACTION": "ONLINE",
}

ALL_STATES = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA",
    "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD",
    "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
    "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC",
    "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
    "DC", "PR", "VI", "GU", "AS", "MP", "XX", "ONLINE",
}

AMOUNT_THRESHOLDS = [10, 50, 100, 500, 1000, 5000]
MAX_TIME_DELTA_YEARS = 10.0
SECONDS_PER_JULIAN_YEAR = 31556951.999999996
TOKEN_COLUMN_ORDER = [
    "amt_token",
    "merch_token",
    "cat_token",
    "mcc_token",
    "hour_token",
    "dow_token",
    "month_token",
    "card_token",
    "chip_token",
    "zip3_token",
    "state_token",
    "cust_token",
]
GROUP_CORPUS_INPUT_COLUMNS = [
    "_input_row_id",
    "time_full",
    "amt_val",
    "merch_hash",
    "mcc_int",
    "hour",
    "dow",
    "month",
    "card",
    "chip_upper",
    "zip3",
    "state_clean",
    "cust",
]


@dataclass
class CorpusBuildStats:
    input_path: Path
    output_path: Path
    sequences: int
    transactions: int


def _industry_label(mcc: int) -> str:
    for lo, hi, label in INDUSTRY_RANGES:
        if lo <= mcc <= hi:
            return label
    return "GENERAL"


def _read_parquet_with_input_row_ids(path: Path) -> Any:
    """Read parquet row groups in parallel and stamp exact input row ids."""
    try:
        import pyarrow.parquet as pq
        import ray
        import ray.data
    except ImportError as exc:
        raise ImportError(
            "Parallel input row id assignment requires pyarrow and ray."
        ) from exc

    parquet_file = pq.ParquetFile(path)
    num_row_groups = parquet_file.num_row_groups
    row_group_offsets = []
    current_offset = 0
    for rg_idx in range(num_row_groups):
        row_group_offsets.append(current_offset)
        current_offset += parquet_file.metadata.row_group(rg_idx).num_rows

    @ray.remote
    def _read_row_group(row_group_idx: int, start_offset: int):
        local_pf = pq.ParquetFile(path)
        table = local_pf.read_row_groups([row_group_idx])
        df = table.to_pandas()
        df["_input_row_id"] = np.arange(
            start_offset,
            start_offset + len(df),
            dtype=np.int64,
        )
        return df

    refs = [
        _read_row_group.remote(rg_idx, start_offset)
        for rg_idx, start_offset in enumerate(row_group_offsets)
    ]
    return ray.data.from_pandas_refs(refs)


def preprocess_and_tokenize_cudf_batch(
    batch: Any,
    amount_strategy: str = "fixed",
) -> Any:
    """Preprocess one transaction batch using cuDF.

    This mirrors the static parts of ``FinancialTokenizerPipeline.preprocess()``.
    Token strings are intentionally deferred until after the account shuffle so
    wide token columns are not carried through the most expensive all-to-all
    stages.
    """
    if amount_strategy != "fixed":
        raise NotImplementedError(
            "Ray corpus builder currently supports amount_strategy='fixed' only."
        )
    try:
        import cudf
    except ImportError as exc:
        raise ImportError(
            "The cuDF preprocessing path requires cudf in the active environment."
        ) from exc

    if not isinstance(batch, cudf.DataFrame):
        batch = cudf.DataFrame.from_pandas(batch)

    df = batch.copy(deep=True)
    df.columns = [c.strip().replace(" ", "_").lower() for c in df.columns]

    amt = (
        df["amount"]
        .fillna("$0")
        .astype(str)
        .str.replace("$", "", regex=False)
    )
    amt_f = amt.astype(float)
    df["amt_val"] = (
        (amt_f >= 10).astype("int32")
        + (amt_f >= 50).astype("int32")
        + (amt_f >= 100).astype("int32")
        + (amt_f >= 500).astype("int32")
        + (amt_f >= 1000).astype("int32")
        + (amt_f >= 5000).astype("int32")
    )

    merch_clean = (
        df["merchant_name"]
        .fillna("")
        .astype(str)
        .str.upper()
        .str.replace(r"[^A-Z0-9\s\-]", "", regex=True)
    )
    df["merch_hash"] = merch_clean.hash_values()

    mcc = df["mcc"].fillna(-1).astype(int)
    df["mcc_int"] = mcc
    df["mcc_str"] = mcc.astype(str)

    date_str = (
        df["year"].fillna(1970).astype(int).astype(str) + "-"
        + df["month"].fillna(1).astype(int).astype(str).str.zfill(2) + "-"
        + df["day"].fillna(1).astype(int).astype(str).str.zfill(2)
        + " "
        + df["time"].fillna("00:00").astype(str)
    )
    dt = cudf.to_datetime(date_str, format="%Y-%m-%d %H:%M")
    df["time_full"] = dt
    df["hour"] = dt.dt.hour.astype(np.int32)
    df["dow"] = dt.dt.dayofweek.astype(np.int32)
    df["month"] = dt.dt.month.astype(np.int32)

    df["card"] = df["card"].fillna(0).astype(int).clip(0, 9)
    df["chip_upper"] = df["use_chip"].fillna("").astype(str).str.upper()

    zip_col = (
        df["zip"].fillna("00000").astype(str)
        .str.replace(".0", "", regex=False)
    )
    df["zip3"] = zip_col.str[:3].str.zfill(3).astype(int)

    state = (
        df["merchant_state"]
        .fillna("XX")
        .astype(str)
        .str.upper()
        .str.strip()
    )
    state = state.where(state != "", "XX")
    df["state_clean"] = state.where(state.isin(list(ALL_STATES)), "XX")

    df["cust"] = df["user"].fillna(0).astype(int).clip(0, 2999)

    return df


def preprocess_and_tokenize_pandas_batch(
    batch: pd.DataFrame,
    amount_strategy: str = "fixed",
) -> pd.DataFrame:
    """Preprocess one transaction batch using pandas.

    This is the CPU equivalent of ``preprocess_and_tokenize_cudf_batch``.
    It intentionally emits the same narrow derived columns consumed by the
    grouped corpus builder, while leaving final token strings until after the
    account shuffle.
    """
    if amount_strategy != "fixed":
        raise NotImplementedError(
            "Ray corpus builder currently supports amount_strategy='fixed' only."
        )
    if not isinstance(batch, pd.DataFrame):
        batch = pd.DataFrame(batch)

    df = batch.copy(deep=True)
    df.columns = [c.strip().replace(" ", "_").lower() for c in df.columns]

    amt = (
        df["amount"]
        .fillna("$0")
        .astype(str)
        .str.replace("$", "", regex=False)
    )
    amt_f = amt.astype(float)
    df["amt_val"] = (
        (amt_f >= 10).astype("int32")
        + (amt_f >= 50).astype("int32")
        + (amt_f >= 100).astype("int32")
        + (amt_f >= 500).astype("int32")
        + (amt_f >= 1000).astype("int32")
        + (amt_f >= 5000).astype("int32")
    )

    merch_clean = (
        df["merchant_name"]
        .fillna("")
        .astype(str)
        .str.upper()
        .str.replace(r"[^A-Z0-9\s\-]", "", regex=True)
    )
    df["merch_hash"] = pd.util.hash_pandas_object(
        merch_clean,
        index=False,
    ).astype("uint64")

    mcc = df["mcc"].fillna(-1).astype(int)
    df["mcc_int"] = mcc
    df["mcc_str"] = mcc.astype(str)

    date_str = (
        df["year"].fillna(1970).astype(int).astype(str) + "-"
        + df["month"].fillna(1).astype(int).astype(str).str.zfill(2) + "-"
        + df["day"].fillna(1).astype(int).astype(str).str.zfill(2)
        + " "
        + df["time"].fillna("00:00").astype(str)
    )
    dt = pd.to_datetime(date_str, format="%Y-%m-%d %H:%M")
    df["time_full"] = dt
    df["hour"] = dt.dt.hour.astype(np.int32)
    df["dow"] = dt.dt.dayofweek.astype(np.int32)
    df["month"] = dt.dt.month.astype(np.int32)

    df["card"] = df["card"].fillna(0).astype(int).clip(0, 9)
    df["chip_upper"] = df["use_chip"].fillna("").astype(str).str.upper()

    zip_col = (
        df["zip"].astype("string").fillna("00000")
        .str.replace(".0", "", regex=False)
    )
    df["zip3"] = zip_col.str[:3].str.zfill(3).astype(int)

    state = (
        df["merchant_state"]
        .fillna("XX")
        .astype(str)
        .str.upper()
        .str.strip()
    )
    state = state.where(state != "", "XX")
    df["state_clean"] = state.where(state.isin(ALL_STATES), "XX")

    df["cust"] = df["user"].fillna(0).astype(int).clip(0, 2999)

    return df


def _build_group_corpus_chunks(
    group: pd.DataFrame,
    merchant_hash_size: int = 2000,
    chunk_size: int = 315,
    include_time_delta: bool = False,
    group_cols: Sequence[str] = ("user", "card"),
) -> pd.DataFrame:
    """Build corpus-line rows for one grouped account history."""
    if group.empty:
        return pd.DataFrame(columns=[*group_cols, "_chunk_id", "tx_count", "corpus_line"])

    work = group.sort_values(["time_full", "_input_row_id"]).reset_index(drop=True).copy()
    work["amt_token"] = "AMT_" + work["amt_val"].astype(np.int64).astype(str)
    work["merch_token"] = "MERCH_" + (
        work["merch_hash"] % merchant_hash_size
    ).astype(np.int64).astype(str)
    work["cat_token"] = "CAT_" + work["mcc_int"].map(_industry_label)
    work["mcc_token"] = "MCC_" + work["mcc_int"].map(
        lambda v: str(v) if int(v) in KNOWN_MCCS else "-1"
    )
    work["hour_token"] = "HOUR_" + work["hour"].astype(np.int64).astype(str).str.zfill(2)
    work["dow_token"] = "DOW_" + work["dow"].astype(np.int64).astype(str)
    work["month_token"] = "MONTH_" + work["month"].astype(np.int64).astype(str).str.zfill(2)
    work["card_token"] = "CARD_" + work["card"].astype(np.int64).astype(str)
    work["chip_token"] = "CHIP_" + work["chip_upper"].map(lambda s: CHIP_MAPPING.get(s, "UNK"))
    work["zip3_token"] = "ZIP3_" + work["zip3"].astype(np.int64).astype(str).str.zfill(3)
    work["state_token"] = "STATE_" + work["state_clean"].astype(str)
    work["cust_token"] = "CUST_" + work["cust"].astype(np.int64).astype(str)

    token_columns = list(TOKEN_COLUMN_ORDER)
    if include_time_delta:
        if "time_delta_s" not in work.columns:
            td = work["time_full"].diff().dt.total_seconds().fillna(0.0).clip(lower=0.0)
            work["time_delta_s"] = td.astype(np.float64)
        tdif = np.log1p(work["time_delta_s"].clip(lower=0.0).to_numpy())
        max_horizon = MAX_TIME_DELTA_YEARS * SECONDS_PER_JULIAN_YEAR
        tdif = np.clip(tdif, 0.0, np.log1p(max_horizon))
        boundaries = np.linspace(0.0, np.log1p(max_horizon), 33)
        tdif_bucket = np.digitize(tdif, boundaries)
        tdif_bucket = np.clip(tdif_bucket, 0, 31)
        work["time_delta_token"] = pd.Series(tdif_bucket, index=work.index).astype(str).radd("TDIF_")
        token_columns.append("time_delta_token")

    work["_txn_text"] = work[token_columns].agg(" ".join, axis=1)

    rows = []
    for chunk_id, start in enumerate(range(0, len(work), chunk_size)):
        chunk = work.iloc[start:start + chunk_size]
        txn_list = chunk["_txn_text"].tolist()
        corpus_line = "<bos> " + " <sep> ".join(txn_list) + " <eos>"
        row = {col: chunk[col].iloc[0] for col in group_cols}
        row["_chunk_id"] = chunk_id
        row["tx_count"] = len(chunk)
        row["corpus_line"] = corpus_line
        rows.append(row)

    return pd.DataFrame(rows)


def _cudf_string_series(value: str, index: Any) -> Any:
    """Create a cuDF string series aligned to an existing index."""
    import cudf

    return cudf.Series([value] * len(index), index=index, dtype="str")


def _build_group_corpus_chunks_cudf(
    group: Any,
    merchant_hash_size: int = 2000,
    chunk_size: int = 315,
    include_time_delta: bool = False,
    group_cols: Sequence[str] = ("user", "card"),
) -> Any:
    """Build corpus-line rows for one grouped account history using cuDF."""
    try:
        import cudf
    except ImportError as exc:
        if isinstance(group, pd.DataFrame):
            return _build_group_corpus_chunks(
                group,
                merchant_hash_size=merchant_hash_size,
                chunk_size=chunk_size,
                include_time_delta=include_time_delta,
                group_cols=group_cols,
            )
        raise ImportError(
            "The GPU grouped corpus builder requires cudf in the active environment."
        ) from exc

    if not isinstance(group, cudf.DataFrame):
        return _build_group_corpus_chunks(
            group,
            merchant_hash_size=merchant_hash_size,
            chunk_size=chunk_size,
            include_time_delta=include_time_delta,
            group_cols=group_cols,
        )

    if group.empty:
        return cudf.DataFrame(
            {
                **{col: cudf.Series([], dtype=group[col].dtype) for col in group_cols},
                "_chunk_id": cudf.Series([], dtype="int64"),
                "tx_count": cudf.Series([], dtype="int64"),
                "corpus_line": cudf.Series([], dtype="str"),
            }
        )

    work = group.sort_values(["time_full", "_input_row_id"]).reset_index(drop=True)
    idx = work.index

    work["amt_token"] = "AMT_" + work["amt_val"].astype("int64").astype("str")
    work["merch_token"] = "MERCH_" + (
        work["merch_hash"] % merchant_hash_size
    ).astype("int64").astype("str")

    cat = _cudf_string_series("GENERAL", idx)
    mcc = work["mcc_int"].astype("int64")
    for lo, hi, label in INDUSTRY_RANGES:
        cat = cat.where(~((mcc >= lo) & (mcc <= hi)), label)
    work["cat_token"] = "CAT_" + cat

    known_mcc = mcc.where(mcc.isin(list(KNOWN_MCCS)), -1)
    work["mcc_token"] = "MCC_" + known_mcc.astype("int64").astype("str")
    work["hour_token"] = (
        "HOUR_" + work["hour"].astype("int64").astype("str").str.zfill(2)
    )
    work["dow_token"] = "DOW_" + work["dow"].astype("int64").astype("str")
    work["month_token"] = (
        "MONTH_" + work["month"].astype("int64").astype("str").str.zfill(2)
    )
    work["card_token"] = "CARD_" + work["card"].astype("int64").astype("str")
    work["chip_token"] = "CHIP_" + work["chip_upper"].map(CHIP_MAPPING).fillna("UNK")
    work["zip3_token"] = "ZIP3_" + work["zip3"].astype("int64").astype("str").str.zfill(3)
    work["state_token"] = "STATE_" + work["state_clean"].astype("str")
    work["cust_token"] = "CUST_" + work["cust"].astype("int64").astype("str")

    token_columns = list(TOKEN_COLUMN_ORDER)
    if include_time_delta:
        if "time_delta_s" not in work.columns:
            td = work["time_full"].diff().dt.total_seconds().fillna(0.0)
            work["time_delta_s"] = td.clip(lower=0.0).astype("float64")
        tdif = work["time_delta_s"].clip(lower=0.0).log1p()
        max_horizon = MAX_TIME_DELTA_YEARS * SECONDS_PER_JULIAN_YEAR
        tdif = tdif.clip(0.0, np.log1p(max_horizon))
        boundaries = np.linspace(0.0, np.log1p(max_horizon), 33)
        import cupy as cp

        tdif_bucket = cudf.Series(
            cp.digitize(tdif.to_cupy(), cp.asarray(boundaries)),
            index=idx,
        )
        tdif_bucket = tdif_bucket.clip(0, 31).astype("int64")
        work["time_delta_token"] = "TDIF_" + tdif_bucket.astype("str")
        token_columns.append("time_delta_token")

    txn_text = work[token_columns[0]].astype("str")
    for col in token_columns[1:]:
        txn_text = txn_text + " " + work[col].astype("str")
    work["_txn_text"] = txn_text

    work["_chunk_id"] = (
        cudf.Series(range(len(work)), index=idx, dtype="int64") // chunk_size
    ).astype("int64")
    work["_tx_count"] = 1

    agg_spec = {col: "first" for col in group_cols}
    agg_spec.update({"_tx_count": "sum", "_txn_text": list})
    chunks = work.groupby("_chunk_id", sort=True).agg(agg_spec).reset_index()
    chunks = chunks.rename(columns={"_tx_count": "tx_count"})
    joined_txns = chunks["_txn_text"].str.join(sep=" <sep> ")
    chunks["corpus_line"] = "<bos> " + joined_txns + " <eos>"

    return chunks[[*group_cols, "_chunk_id", "tx_count", "corpus_line"]]


def _write_corpus_lines(dataset: Any, output_path: Path) -> CorpusBuildStats:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sequences = 0
    transactions = 0
    with output_path.open("w", encoding="utf-8") as f:
        for batch in dataset.iter_batches(batch_format="pandas"):
            if batch.empty:
                continue
            for line in batch["corpus_line"].tolist():
                f.write(line + "\n")
            sequences += len(batch)
            transactions += int(batch["tx_count"].sum())

    return CorpusBuildStats(
        input_path=Path(),
        output_path=output_path,
        sequences=sequences,
        transactions=transactions,
    )


def build_decoder_corpus_with_ray(
    input_path: str | Path,
    output_path: str | Path,
    merchant_hash_size: int = 2000,
    chunk_size: int = 315,
    merchant_hash_batch_size: int = 100_000,
    preprocess_num_gpus: float = 0.0,
    group_batch_format: str = "pandas",
    group_num_gpus: float = 1.0,
    include_time_delta: bool = False,
    amount_strategy: str = "fixed",
    group_cols: Sequence[str] = ("user", "card"),
) -> CorpusBuildStats:
    """Build a decoder corpus text file from a parquet split using Ray Data.

    Row-level preprocessing runs on CPU with pandas by default. Set
    ``preprocess_num_gpus`` above zero to use the cuDF preprocessing path.
    Grouped chunk assembly defaults to pandas because account-level groups are
    small, but can be run with cuDF by setting ``group_batch_format="cudf"``.
    """
    try:
        import ray.data
    except ImportError as exc:
        raise ImportError(
            "Ray is required for the additive corpus builder. "
            "Install it in the active environment, for example: `pip install ray[data]`."
        ) from exc
    input_path = Path(input_path)
    output_path = Path(output_path)
    if preprocess_num_gpus < 0:
        raise ValueError("preprocess_num_gpus must be non-negative.")
    if group_batch_format not in {"pandas", "cudf"}:
        raise ValueError("group_batch_format must be 'pandas' or 'cudf'.")
    if group_batch_format == "cudf" and group_num_gpus <= 0:
        raise ValueError(
            "group_num_gpus must be positive when group_batch_format='cudf'."
        )

    use_cudf_preprocess = preprocess_num_gpus > 0
    needs_ray_gpu_resource = use_cudf_preprocess or group_batch_format == "cudf"
    if needs_ray_gpu_resource:
        try:
            import cudf  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "cuDF is required when preprocessing or grouped assembly uses "
                '`batch_format="cudf"`.'
            ) from exc

    if needs_ray_gpu_resource:
        cluster_gpus = (
            ray.data.DataContext.get_current()
            .execution_options
            .resource_limits
            .gpu
        )
        if cluster_gpus == 0:
            # Fall back to cluster-level resource inspection when DataContext has no explicit limit.
            import ray

            available_gpus = ray.cluster_resources().get("GPU", 0.0)
            if available_gpus < 1:
                raise RuntimeError(
                    "cuDF-backed Ray stages need at least one Ray GPU "
                    "resource. Start Ray with GPU resources, leave "
                    "preprocess_num_gpus=0 for CPU preprocessing, and keep "
                    "group_batch_format='pandas' for CPU grouped assembly."
                )

    ds = _read_parquet_with_input_row_ids(input_path)
    preprocess_kwargs = {
        "batch_size": merchant_hash_batch_size,
        "fn_kwargs": {"amount_strategy": amount_strategy},
    }
    if use_cudf_preprocess:
        preprocess_fn = preprocess_and_tokenize_cudf_batch
        preprocess_kwargs["batch_format"] = "cudf"
        preprocess_kwargs["num_gpus"] = preprocess_num_gpus
    else:
        preprocess_fn = preprocess_and_tokenize_pandas_batch
        preprocess_kwargs["batch_format"] = "pandas"
    ds = ds.map_batches(preprocess_fn, **preprocess_kwargs)
    group_input_columns = list(
        dict.fromkeys([*group_cols, *GROUP_CORPUS_INPUT_COLUMNS])
    )
    ds = ds.select_columns(group_input_columns)
    group_fn = (
        _build_group_corpus_chunks_cudf
        if group_batch_format == "cudf"
        else _build_group_corpus_chunks
    )
    group_kwargs = {
        "merchant_hash_size": merchant_hash_size,
        "chunk_size": chunk_size,
        "include_time_delta": include_time_delta,
        "group_cols": tuple(group_cols),
    }
    map_groups_kwargs = {
        "batch_format": group_batch_format,
        "fn_kwargs": group_kwargs,
    }
    if group_batch_format == "cudf":
        map_groups_kwargs["num_gpus"] = group_num_gpus

    ds = ds.groupby(list(group_cols)).map_groups(group_fn, **map_groups_kwargs)
    ds = ds.sort(list(group_cols) + ["_chunk_id"])

    stats = _write_corpus_lines(ds, output_path)
    stats.input_path = input_path
    return stats


def build_default_corpora_with_ray(
    project_root: str | Path,
    merchant_hash_size: int = 2000,
    chunk_size: int = 315,
    merchant_hash_batch_size: int = 100_000,
    preprocess_num_gpus: float = 0.0,
    group_batch_format: str = "pandas",
    group_num_gpus: float = 1.0,
    include_time_delta: bool = False,
    overwrite: bool = False,
) -> list[CorpusBuildStats]:
    """Build the repo's default train/val/test corpora with the Ray path."""
    root = Path(project_root)
    temporal_split_dir = root / "data" / "TabFormer" / "temporal_split"
    corpus_dir = root / "data_ray" / "decoder_corpus"

    split_specs = [
        ("train", temporal_split_dir / "train.parquet", corpus_dir / "train_corpus.txt"),
        ("val", temporal_split_dir / "val.parquet", corpus_dir / "val_corpus.txt"),
        ("test", temporal_split_dir / "test.parquet", corpus_dir / "test_corpus.txt"),
    ]

    results = []
    for _, input_path, output_path in split_specs:
        if output_path.exists() and not overwrite:
            continue
        results.append(
            build_decoder_corpus_with_ray(
                input_path=input_path,
                output_path=output_path,
                merchant_hash_size=merchant_hash_size,
                chunk_size=chunk_size,
                merchant_hash_batch_size=merchant_hash_batch_size,
                preprocess_num_gpus=preprocess_num_gpus,
                group_batch_format=group_batch_format,
                group_num_gpus=group_num_gpus,
                include_time_delta=include_time_delta,
            )
        )
    return results
