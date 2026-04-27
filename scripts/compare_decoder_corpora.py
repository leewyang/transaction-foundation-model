#!/usr/bin/env python
"""Compare original and Ray-generated decoder corpora."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import zip_longest
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def line_count(path: Path) -> int:
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def token_prefix(token: str) -> str:
    if token.startswith("<") and token.endswith(">"):
        return token
    return token.split("_", 1)[0]


def normalize_token(token: str, ignored_prefixes: set[str]) -> str:
    prefix = token_prefix(token)
    if prefix in ignored_prefixes and not token.startswith("<"):
        return f"{prefix}_<ignored>"
    return token


def normalize_line(line: str, ignored_prefixes: set[str]) -> str:
    tokens = line.strip().split()
    return " ".join(normalize_token(tok, ignored_prefixes) for tok in tokens)


def first_token_difference(a: str | None, b: str | None) -> tuple[int | None, str | None, str | None]:
    if a is None or b is None:
        return None, a, b
    a_tokens = a.split()
    b_tokens = b.split()
    for pos, (at, bt) in enumerate(zip_longest(a_tokens, b_tokens, fillvalue=None), 1):
        if at != bt:
            return pos, at, bt
    return None, None, None


def compare_files(
    original: Path,
    candidate: Path,
    max_token_diffs: int,
    ignored_prefixes: set[str],
) -> dict:
    result = {
        "original": original,
        "candidate": candidate,
        "original_lines": line_count(original),
        "candidate_lines": line_count(candidate),
        "original_sha256": sha256(original),
        "candidate_sha256": sha256(candidate),
        "identical": False,
        "identical_normalized": False,
        "first_diff_line": None,
        "first_original": None,
        "first_candidate": None,
        "prefix_diffs": Counter(),
        "first_normalized_diff_line": None,
        "first_normalized_original": None,
        "first_normalized_candidate": None,
        "first_normalized_token_pos": None,
        "first_normalized_token_original": None,
        "first_normalized_token_candidate": None,
    }

    with original.open("r", encoding="utf-8") as fa, candidate.open("r", encoding="utf-8") as fb:
        for lineno, (a, b) in enumerate(zip_longest(fa, fb, fillvalue=None), 1):
            if a != b and result["first_diff_line"] is None:
                result["first_diff_line"] = lineno
                result["first_original"] = None if a is None else a.rstrip("\n")
                result["first_candidate"] = None if b is None else b.rstrip("\n")

                if a is not None and b is not None and max_token_diffs > 0:
                    a_tokens = a.strip().split()
                    b_tokens = b.strip().split()
                    for at, bt in zip_longest(a_tokens, b_tokens, fillvalue=None):
                        if at == bt:
                            continue
                        if at is not None:
                            result["prefix_diffs"][token_prefix(at)] += 1
                        if bt is not None:
                            result["prefix_diffs"][token_prefix(bt)] += 1
                        if sum(result["prefix_diffs"].values()) >= max_token_diffs:
                            break

            norm_a = None if a is None else normalize_line(a, ignored_prefixes)
            norm_b = None if b is None else normalize_line(b, ignored_prefixes)
            if norm_a != norm_b and result["first_normalized_diff_line"] is None:
                result["first_normalized_diff_line"] = lineno
                result["first_normalized_original"] = norm_a
                result["first_normalized_candidate"] = norm_b
                tok_pos, tok_orig, tok_cand = first_token_difference(norm_a, norm_b)
                result["first_normalized_token_pos"] = tok_pos
                result["first_normalized_token_original"] = tok_orig
                result["first_normalized_token_candidate"] = tok_cand

        result["identical"] = result["first_diff_line"] is None
        result["identical_normalized"] = result["first_normalized_diff_line"] is None

    return result


def default_split_paths(root: Path) -> list[tuple[str, Path, Path]]:
    return [
        (
            split,
            root / "data" / "decoder_corpus" / f"{split}_corpus.txt",
            root / "data_ray" / "decoder_corpus" / f"{split}_corpus.txt",
        )
        for split in ("train", "val", "test")
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root.",
    )
    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        help="Compare one split only. Defaults to all standard splits.",
    )
    parser.add_argument(
        "--original",
        type=Path,
        help="Explicit original corpus path. Requires --candidate.",
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        help="Explicit comparison corpus path. Requires --original.",
    )
    parser.add_argument(
        "--max-token-diffs",
        type=int,
        default=100,
        help="Maximum token-level prefix differences to count on the first differing line.",
    )
    parser.add_argument(
        "--ignore-prefix",
        action="append",
        default=[],
        help="Token prefix to normalize away during a second-pass comparison. Repeat as needed, e.g. --ignore-prefix MERCH.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if bool(args.original) != bool(args.candidate):
        raise SystemExit("Pass both --original and --candidate together.")

    if args.original:
        pairs = [("custom", args.original, args.candidate)]
    else:
        pairs = default_split_paths(args.project_root)
        if args.split:
            pairs = [item for item in pairs if item[0] == args.split]

    ignored_prefixes = set(args.ignore_prefix)

    for name, original, candidate in pairs:
        print(f"[{name}]")
        if not original.exists():
            print(f"missing original: {original}")
            print()
            continue
        if not candidate.exists():
            print(f"missing candidate: {candidate}")
            print()
            continue

        result = compare_files(
            original,
            candidate,
            args.max_token_diffs,
            ignored_prefixes,
        )
        print(f"original : {original}")
        print(f"candidate: {candidate}")
        print(
            f"lines    : {result['original_lines']} vs {result['candidate_lines']}"
        )
        print(
            f"sha256   : {result['original_sha256'][:16]} vs {result['candidate_sha256'][:16]}"
        )

        if result["identical"]:
            print("status   : identical")
        else:
            print(f"status   : different at line {result['first_diff_line']}")
            print(f"orig     : {result['first_original'][:240] if result['first_original'] else '<missing>'}")
            print(f"cand     : {result['first_candidate'][:240] if result['first_candidate'] else '<missing>'}")
            if result["prefix_diffs"]:
                summary = ", ".join(
                    f"{k}={v}" for k, v in result["prefix_diffs"].most_common()
                )
                print(f"prefixes : {summary}")
        if ignored_prefixes:
            ignored_label = ",".join(sorted(ignored_prefixes))
            if result["identical_normalized"]:
                print(f"normalized({ignored_label}): identical")
            else:
                print(
                    f"normalized({ignored_label}): different at line "
                    f"{result['first_normalized_diff_line']}"
                )
                print(
                    "norm orig: "
                    f"{result['first_normalized_original'][:240] if result['first_normalized_original'] else '<missing>'}"
                )
                print(
                    "norm cand: "
                    f"{result['first_normalized_candidate'][:240] if result['first_normalized_candidate'] else '<missing>'}"
                )
                if result["first_normalized_token_pos"] is not None:
                    print(
                        f"norm token: pos {result['first_normalized_token_pos']} | "
                        f"orig={result['first_normalized_token_original']} | "
                        f"cand={result['first_normalized_token_candidate']}"
                    )
        print()


if __name__ == "__main__":
    main()
