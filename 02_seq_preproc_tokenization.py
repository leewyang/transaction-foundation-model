
#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sequential Python version of ``02_seq_preproc_tokenization.ipynb``.

This keeps the original notebook corpus contract:

    data/TabFormer/temporal_split/{train,val,test}.parquet
        -> data/decoder_corpus/{train,val,test}_corpus.txt

Examples
--------
Build all default corpora, skipping existing outputs:

    python 02_seq_preproc_tokenization.py

Regenerate the train split for comparison with the Ray implementation:

    python 02_seq_preproc_tokenization.py --split train --overwrite

Write sequential outputs to a separate directory:

    python 02_seq_preproc_tokenization.py --all-splits --output-dir data_seq/decoder_corpus --overwrite

Build all corpora from an alternate temporal split directory:

    python 02_seq_preproc_tokenization.py --input data/TabFormer/temporal_split_v3 --all-splits --overwrite
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import time
import warnings


warnings.filterwarnings("ignore", category=FutureWarning, module="torch.cuda")

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MERCHANT_HASH_SIZE = 2000
DEFAULT_CHUNK_SIZE = 315
SPLIT_NAMES = ("train", "val", "test")


@dataclass
class CorpusBuildStats:
    split_name: str
    input_path: Path
    output_path: Path
    sequences: int
    transactions: int
    seconds: float
    skipped: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="Repository root. Defaults to the directory containing this file.",
    )
    parser.add_argument(
        "--all-splits",
        action="store_true",
        help=(
            "Build train/val/test using the repository default paths, or the "
            "--input directory when one is provided. This is also the default "
            "when no split or explicit input is provided."
        ),
    )
    parser.add_argument(
        "--split",
        choices=SPLIT_NAMES,
        action="append",
        help="Split to build. Repeat to build multiple splits.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help=(
            "Input parquet split file, or a directory containing "
            "train/val/test parquet files when used with --all-splits or --split."
        ),
    )
    parser.add_argument("--output", type=Path, help="Output corpus text file.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory for split outputs. Defaults to data/decoder_corpus.",
    )
    parser.add_argument(
        "--merchant-hash-size",
        type=int,
        default=DEFAULT_MERCHANT_HASH_SIZE,
    )
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument(
        "--include-time-delta",
        action="store_true",
        help="Include the optional TDIF token from FinancialTokenizerPipeline.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing corpus files instead of keeping them.",
    )
    parser.add_argument(
        "--run-demo",
        action="store_true",
        help="Run the notebook's tokenizer demonstration before corpus generation.",
    )
    return parser.parse_args()


def add_project_to_path(project_root: Path) -> None:
    project_root = project_root.resolve()
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))


def resolve_path(path: Path, project_root: Path) -> Path:
    if path.is_absolute():
        return path
    return project_root / path


def default_split_specs(
    project_root: Path,
    output_dir: Path | None,
    selected_splits: list[str] | None,
    input_dir: Path | None = None,
) -> list[tuple[str, Path, Path]]:
    temporal_split_dir = input_dir or (
        project_root / "data" / "TabFormer" / "temporal_split"
    )
    temporal_split_dir = resolve_path(temporal_split_dir, project_root)
    corpus_dir = output_dir or project_root / "data" / "decoder_corpus"
    corpus_dir = resolve_path(corpus_dir, project_root)

    wanted = list(dict.fromkeys(selected_splits or list(SPLIT_NAMES)))
    return [
        (
            split_name,
            temporal_split_dir / f"{split_name}.parquet",
            corpus_dir / f"{split_name}_corpus.txt",
        )
        for split_name in wanted
    ]


def resolve_split_specs(
    args: argparse.Namespace,
    project_root: Path,
) -> list[tuple[str, Path, Path]]:
    if args.all_splits and args.split:
        raise SystemExit("--all-splits cannot be combined with --split")

    if args.output and not args.input:
        raise SystemExit(
            "Pass --input with --output for an explicit single-split build."
        )

    if not args.input:
        return default_split_specs(project_root, args.output_dir, args.split)

    input_path = resolve_path(args.input, project_root)
    wants_directory_splits = args.all_splits or bool(args.split)
    input_is_file = input_path.exists() and input_path.is_file()
    input_is_dir = input_path.exists() and input_path.is_dir()
    input_looks_like_parquet = input_path.suffix.lower() == ".parquet"

    if wants_directory_splits:
        if input_is_file or input_looks_like_parquet:
            raise SystemExit(
                "--input must be a directory when combined with --all-splits "
                "or --split."
            )
        if args.output:
            raise SystemExit(
                "--output cannot be combined with a directory split build. "
                "Use --output-dir for split outputs."
            )
        selected_splits = None if args.all_splits else args.split
        return default_split_specs(
            project_root,
            args.output_dir,
            selected_splits,
            input_dir=input_path,
        )

    if input_is_dir:
        raise SystemExit("Directory --input requires --all-splits or --split.")

    if args.output_dir:
        raise SystemExit(
            "--output-dir cannot be combined with an explicit single-split input. "
            "Use --output instead."
        )

    if not args.output:
        raise SystemExit(
            "Pass both --input and --output for an explicit single-split build, "
            "or combine directory --input with --all-splits or --split."
        )

    return [
        (
            input_path.stem,
            input_path,
            resolve_path(args.output, project_root),
        )
    ]


def validate_split_specs(specs: list[tuple[str, Path, Path]]) -> None:
    missing = [input_path for _, input_path, _ in specs if not input_path.exists()]
    if missing:
        formatted = "\n".join(f"  {path}" for path in missing)
        raise SystemExit(
            "Missing input parquet file(s). Run notebook 01 first if you are "
            "using the default temporal split:\n"
            f"{formatted}"
        )


def count_lines(path: Path) -> int:
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def find_group_cols(gdf) -> list[str]:
    group_cols = []
    for col_name in ("user", "User", "cust"):
        if col_name in gdf.columns:
            group_cols.append(col_name)
            break
    for col_name in ("card", "Card", "card_id"):
        if col_name in gdf.columns:
            group_cols.append(col_name)
            break
    if not group_cols:
        group_cols = [gdf.columns[0]]
    return group_cols


def write_lines(lines: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")


def build_decoder_corpus_sequential(
    split_name: str,
    input_path: Path,
    output_path: Path,
    merchant_hash_size: int,
    chunk_size: int,
    include_time_delta: bool,
    overwrite: bool,
) -> CorpusBuildStats:
    if output_path.exists() and not overwrite:
        n_lines = count_lines(output_path)
        print(f"[{split_name}] Corpus already exists: {n_lines:,} sequences")
        return CorpusBuildStats(
            split_name=split_name,
            input_path=input_path,
            output_path=output_path,
            sequences=n_lines,
            transactions=0,
            seconds=0.0,
            skipped=True,
        )

    try:
        import cudf
    except ImportError as exc:
        raise SystemExit(
            "cuDF is required for the sequential notebook implementation. "
            "Run this inside the NeMo/RAPIDS container from README.md."
        ) from exc

    from src.tokenizer import FinancialTokenizerPipeline

    print()
    print("=" * 60)
    print(f"Generating decoder corpus for {split_name}")
    print("=" * 60)

    t0 = time.time()
    gdf = cudf.read_parquet(str(input_path))
    n_rows = len(gdf)
    print(f"  Loaded {n_rows:,} rows in {time.time() - t0:.1f}s")

    pipeline = FinancialTokenizerPipeline(
        merchant_hash_size=merchant_hash_size,
        include_time_delta=include_time_delta,
    )
    gdf_proc = pipeline.preprocess(gdf)
    pipeline.fit(gdf_proc)
    token_df = pipeline.transform(gdf_proc)

    group_cols = find_group_cols(gdf_proc)
    print(f"  Grouping by: {group_cols}")
    tokens_per_transaction = len(token_df.columns) + 1
    print(
        f"  Chunk size: {chunk_size} transactions "
        f"(~{chunk_size * tokens_per_transaction} tokens)"
    )

    corpus_lines = pipeline.to_corpus_lines(
        token_df,
        gdf_proc,
        group_cols,
        chunk_size=chunk_size,
    )
    write_lines(corpus_lines, output_path)

    elapsed = time.time() - t0
    print(f"  Generated {len(corpus_lines):,} sequences in {elapsed:.1f}s")
    print(f"  Saved to: {output_path}")

    if corpus_lines:
        sample = corpus_lines[0]
        n_tokens = len(sample.split())
        n_seps = sample.count("<sep>")
        print(f"  Sample: {n_tokens} tokens, {n_seps + 1} transactions")
        print(f"  Preview: {sample[:200]}...")

    return CorpusBuildStats(
        split_name=split_name,
        input_path=input_path,
        output_path=output_path,
        sequences=len(corpus_lines),
        transactions=n_rows,
        seconds=elapsed,
    )


def run_tokenizer_demo(merchant_hash_size: int, include_time_delta: bool) -> None:
    try:
        import cudf
    except ImportError as exc:
        raise SystemExit(
            "cuDF is required for the tokenizer demo. "
            "Run this inside the NeMo/RAPIDS container from README.md."
        ) from exc

    from src.tokenizer import FinancialTabularTokenizer, FinancialTokenizerPipeline

    pipeline = FinancialTokenizerPipeline(
        merchant_hash_size=merchant_hash_size,
        include_time_delta=include_time_delta,
    )
    fin_tokenizer = FinancialTabularTokenizer(
        merchant_hash_size=merchant_hash_size,
        include_time_delta=include_time_delta,
    )

    print(f"Financial Vocab Size: {fin_tokenizer.get_vocab_size()}")
    print(f"  Pipeline steps    : {len(pipeline.tokenizer_order)}")
    print(f"  Step names        : {pipeline.tokenizer_order}")

    sample_df = cudf.DataFrame(
        {
            "Amount": ["$42.75"],
            "Merchant Name": ["3527213246127876953"],
            "MCC": [5411],
            "Year": [2025],
            "Month": [1],
            "Day": [15],
            "Time": ["09:32"],
            "Card": [0],
            "Use Chip": ["Chip Transaction"],
            "Zip": ["95113.0"],
            "Merchant State": ["CA"],
            "User": [1001],
        }
    )

    processed = FinancialTokenizerPipeline.preprocess(sample_df)
    pipeline.fit(processed)
    token_df = pipeline.transform(processed)

    print("Pipeline token output (one column per field):")
    print(token_df.to_pandas().iloc[0].to_dict())

    token_cols = list(token_df.columns)
    txn_str = " ".join(token_df[c].to_pandas().iloc[0] for c in token_cols)
    financial_text = f"<bos> {txn_str} <eos>"
    fin_tokens = financial_text.split()

    raw_tabular_text = (
        "$42.75, 3527213246127876953, 5411, "
        "2025-01-15, 09:32, 0, Chip Transaction, "
        "95113, CA, 1001"
    )

    print()
    print("=" * 70)
    print("TOKENIZER COMPARISON: Same Transaction, Two Approaches")
    print("=" * 70)
    print()
    print("--- Financial Tokenizer (domain-specific pipeline) ---")
    print("Input : raw tabular fields -> binning + hashing + encoding")
    print(f"Count : {len(fin_tokens)} tokens")
    print(f"Tokens: {fin_tokens}")

    try:
        from transformers import AutoTokenizer

        gpt2_tokenizer = AutoTokenizer.from_pretrained("gpt2")
        gpt2_tokens = gpt2_tokenizer.tokenize(raw_tabular_text)
    except Exception as exc:
        print()
        print(f"Skipping GPT-2 comparison: {exc}")
        return

    print()
    print("--- GPT-2 BPE Tokenizer (on raw tabular text) ---")
    print(f"Input : {raw_tabular_text}")
    print(f"Count : {len(gpt2_tokens)} tokens")
    print(f"Tokens: {gpt2_tokens}")

    context_window = 4096
    tokens_per_txn_sep = 1
    fin_per_txn = len(fin_tokens) - 2
    fin_txns_per_seq = context_window // (fin_per_txn + tokens_per_txn_sep)
    gpt2_txns_per_seq = context_window // (len(gpt2_tokens) + tokens_per_txn_sep)

    print()
    print("=" * 70)
    print("TOKENIZER COMPARISON SUMMARY")
    print("=" * 70)
    print(
        f"{'Tokenizer':<20} {'Tokens/Txn':>12} "
        f"{'Compression':>14} {'Txns in 4096':>15}"
    )
    print("-" * 70)
    print(
        f"{'Financial':<20} {fin_per_txn:>12} "
        f"{'1x (baseline)':>14} {f'~{fin_txns_per_seq}':>15}"
    )
    print(
        f"{'GPT-2 (BPE)':<20} {len(gpt2_tokens):>12} "
        f"{f'{len(gpt2_tokens) / fin_per_txn:.1f}x more':>14} "
        f"{f'~{gpt2_txns_per_seq}':>15}"
    )


def print_corpus_summary(specs: list[tuple[str, Path, Path]]) -> None:
    print()
    print("Corpus Summary:")
    print("=" * 60)
    for split_name, _, output_path in specs:
        if not output_path.exists():
            print(f"  {split_name.title():6s}: missing  {output_path}")
            continue
        n_lines = count_lines(output_path)
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(
            f"  {split_name.title():6s}: {n_lines:>8,} sequences  "
            f"({size_mb:>7.1f} MB)  {output_path.name}"
        )

    train_outputs = [
        output
        for split_name, _, output in specs
        if split_name == "train" and output.exists()
    ]
    if train_outputs:
        train_path = train_outputs[0]
        print()
        print(f"First 3 lines of {train_path.name}:")
        with train_path.open("r", encoding="utf-8") as f:
            for _ in range(3):
                line = f.readline().strip()
                if not line:
                    break
                print(f"  {line[:120]}...")


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    add_project_to_path(project_root)

    specs = resolve_split_specs(args, project_root)

    validate_split_specs(specs)

    print(f"Project Root      : {project_root}")
    print(f"Output Corpora    : {specs[0][2].parent}")
    for split_name, input_path, output_path in specs:
        print(f"  {split_name.title():5s} Input  : {input_path}")
        print(f"  {split_name.title():5s} Output : {output_path}")

    if args.run_demo:
        run_tokenizer_demo(args.merchant_hash_size, args.include_time_delta)

    results = []
    for split_name, input_path, output_path in specs:
        result = build_decoder_corpus_sequential(
            split_name=split_name,
            input_path=input_path,
            output_path=output_path,
            merchant_hash_size=args.merchant_hash_size,
            chunk_size=args.chunk_size,
            include_time_delta=args.include_time_delta,
            overwrite=args.overwrite,
        )
        results.append(result)

    print_corpus_summary(specs)

    built = [result for result in results if not result.skipped]
    if built:
        total_sequences = sum(result.sequences for result in built)
        total_transactions = sum(result.transactions for result in built)
        total_seconds = sum(result.seconds for result in built)
        print()
        print(
            f"Built {total_sequences:,} sequences from {total_transactions:,} "
            f"transactions in {total_seconds:.1f}s."
        )


if __name__ == "__main__":
    main()
