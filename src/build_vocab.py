#!/usr/bin/env python3
"""Build a vocabulary of CUIs/RxCUIs from cTAKES concept CSVs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable

import pandas as pd

from .ctakes_to_events import rows_to_events

SPECIAL_TOKENS = ["<PAD>", "<MASK>"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build vocabulary from cTAKES *_concepts.csv files.")
    parser.add_argument("inputs", nargs="+", help="Files or directories containing *_concepts.csv data.")
    parser.add_argument("--min-freq", type=int, default=1, help="Minimum frequency to keep a token.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path for the vocab mapping.")
    return parser.parse_args()


def expand_inputs(paths: Iterable[str]) -> list[Path]:
    expanded: list[Path] = []
    for item in paths:
        p = Path(item)
        if p.is_dir():
            expanded.extend(sorted(p.glob("**/*concept*.csv")))
        elif p.is_file():
            expanded.append(p)
    return expanded


def build_vocab(paths: list[Path], min_freq: int) -> Dict[str, int]:
    counter: Counter[str] = Counter()
    for csv_path in paths:
        df = pd.read_csv(csv_path)
        events = rows_to_events(df, source_path=str(csv_path))
        for event in events:
            counter[event.code] += 1
    vocab: Dict[str, int] = {}
    for token in SPECIAL_TOKENS:
        vocab[token] = len(vocab)
    for token, freq in counter.most_common():
        if freq < min_freq or token in vocab:
            continue
        vocab[token] = len(vocab)
    return vocab


def main() -> None:
    args = parse_args()
    csv_paths = expand_inputs(args.inputs)
    if not csv_paths:
        raise SystemExit("No CSV files matched the provided inputs.")
    vocab = build_vocab(csv_paths, args.min_freq)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(vocab, indent=2, sort_keys=True))
    print(f"Wrote vocab with {len(vocab)} entries to {args.out}")


if __name__ == "__main__":
    main()
