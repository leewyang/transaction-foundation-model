#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build decoder corpora with the additive Ray Data implementation.

Examples
--------
Build the repo's default train/val/test outputs:

    python scripts/build_decoder_corpus_ray.py --all-splits

Build a single split:

    python scripts/build_decoder_corpus_ray.py \
      --input data/TabFormer/temporal_split/train.parquet \
      --output data_ray/decoder_corpus/train_corpus.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ray_decoder_corpus import build_decoder_corpus_with_ray, build_default_corpora_with_ray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Input parquet split.")
    parser.add_argument("--output", type=Path, help="Output corpus text file.")
    parser.add_argument(
        "--all-splits",
        action="store_true",
        help="Build train/val/test corpora using the repository default paths.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="Repository root for default split discovery.",
    )
    parser.add_argument("--merchant-hash-size", type=int, default=2000)
    parser.add_argument(
        "--merchant-hash-batch-size",
        type=int,
        default=100_000,
        help="Batch size for the preprocessing stage.",
    )
    parser.add_argument(
        "--preprocess-num-gpus",
        type=float,
        default=0.0,
        help=(
            "GPU fraction reserved per preprocessing worker. Use 0 for the "
            "default CPU/pandas path; values above 0 enable cuDF preprocessing."
        ),
    )
    parser.add_argument(
        "--group-num-gpus",
        type=float,
        default=1.0,
        help=(
            "GPU fraction reserved per grouped corpus assembly worker when "
            "--group-batch-format=cudf."
        ),
    )
    parser.add_argument(
        "--group-batch-format",
        choices=["pandas", "cudf"],
        default="pandas",
        help=(
            "Batch format for grouped corpus assembly. Use cudf to try GPU "
            "grouped assembly."
        ),
    )
    parser.add_argument(
        "--shuffle-strategy",
        choices=["hash", "gpu"],
        default="hash",
        help="Ray Data shuffle strategy. Use `gpu` to enable ShuffleStrategy.GPU_SHUFFLE.",
    )
    parser.add_argument(
        "--gpu-shuffle-num-actors",
        type=int,
        default=None,
        help="Optional number of GPU shuffle actors/ranks. Defaults to Ray's auto-detected GPU count.",
    )
    parser.add_argument("--chunk-size", type=int, default=315)
    parser.add_argument("--include-time-delta", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--ray-address",
        default=None,
        help="Optional Ray cluster address. Omit for local mode.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.all_splits:
        if args.input or args.output:
            raise SystemExit("--all-splits cannot be combined with --input/--output")
    else:
        if not args.input or not args.output:
            raise SystemExit("Pass --all-splits or both --input and --output")
        if args.output.exists() and not args.overwrite:
            raise SystemExit(
                f"Refusing to overwrite existing output: {args.output}. Pass --overwrite."
            )

    try:
        import ray
    except ImportError as exc:
        raise SystemExit(
            "Ray is not installed in this environment. Install it first, for example: `pip install ray[data]`."
        ) from exc

    init_kwargs = {"ignore_reinit_error": True}
    if args.ray_address:
        init_kwargs["address"] = args.ray_address
    ray.init(**init_kwargs)

    try:
        from ray.data import DataContext
        from ray.data.context import ShuffleStrategy

        ctx = DataContext.get_current()
        if args.shuffle_strategy == "gpu":
            ctx.shuffle_strategy = ShuffleStrategy.GPU_SHUFFLE
            if args.gpu_shuffle_num_actors is not None:
                ctx.gpu_shuffle_num_actors = args.gpu_shuffle_num_actors
        else:
            ctx.shuffle_strategy = ShuffleStrategy.HASH_SHUFFLE

        if args.all_splits:
            results = build_default_corpora_with_ray(
                project_root=args.project_root,
                merchant_hash_size=args.merchant_hash_size,
                chunk_size=args.chunk_size,
                merchant_hash_batch_size=args.merchant_hash_batch_size,
                preprocess_num_gpus=args.preprocess_num_gpus,
                group_batch_format=args.group_batch_format,
                group_num_gpus=args.group_num_gpus,
                include_time_delta=args.include_time_delta,
                overwrite=args.overwrite,
            )
            if not results:
                print("No corpora built. Existing outputs were kept.")
            for stats in results:
                print(
                    f"{stats.input_path} -> {stats.output_path} | "
                    f"{stats.sequences:,} sequences | {stats.transactions:,} transactions"
                )
        else:
            stats = build_decoder_corpus_with_ray(
                input_path=args.input,
                output_path=args.output,
                merchant_hash_size=args.merchant_hash_size,
                chunk_size=args.chunk_size,
                merchant_hash_batch_size=args.merchant_hash_batch_size,
                preprocess_num_gpus=args.preprocess_num_gpus,
                group_batch_format=args.group_batch_format,
                group_num_gpus=args.group_num_gpus,
                include_time_delta=args.include_time_delta,
            )
            print(
                f"{stats.input_path} -> {stats.output_path} | "
                f"{stats.sequences:,} sequences | {stats.transactions:,} transactions"
            )
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
