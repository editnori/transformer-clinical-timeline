#!/usr/bin/env python3
"""Fit a hierarchical LDA model over cTAKES concept bags."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd
import tomotopy as tp

from .topic_utils import save_note_topics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Derive HLDA topics for cTAKES notes.")
    parser.add_argument("--data-glob", required=True, help="Glob pattern for *_concepts.csv files.")
    parser.add_argument("--depth", type=int, default=3, help="Depth of the HLDA tree (>=2).")
    parser.add_argument("--iters", type=int, default=200, help="Number of Gibbs iterations.")
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--eta", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-doc-len", type=int, default=5, help="Skip documents with <N tokens.")
    parser.add_argument("--out", type=Path, default=Path("artifacts/note_topics.json"))
    parser.add_argument("--summary", type=Path, help="Optional path to save topic summaries (JSON).")
    parser.add_argument("--top-n", type=int, default=15, help="Tokens to record per topic in summary.")
    parser.add_argument("--log-every", type=int, default=20)
    return parser.parse_args()


def load_docs(paths: List[str], min_len: int) -> tuple[List[List[str]], List[str]]:
    documents: List[List[str]] = []
    note_ids: List[str] = []
    for csv_path in paths:
        df = pd.read_csv(csv_path)
        cuis = [str(cui).strip() for cui in df.get("core:CUI", pd.Series(dtype=str)).dropna().astype(str) if str(cui).strip()]
        if len(cuis) < min_len:
            continue
        documents.append(cuis)
        note_ids.append(Path(csv_path).name)
    return documents, note_ids


def main() -> None:
    args = parse_args()
    csv_paths = sorted(glob.glob(args.data_glob))
    if not csv_paths:
        raise SystemExit("No CSV files matched the provided glob.")

    docs, note_ids = load_docs(csv_paths, args.min_doc_len)
    if not docs:
        raise SystemExit("No documents met the minimum length requirement.")

    model = tp.HLDAModel(depth=args.depth, alpha=args.alpha, eta=args.eta, seed=args.seed)
    for doc in docs:
        model.add_doc(doc)

    for it in range(1, args.iters + 1):
        model.train(1)
        if args.log_every and it % args.log_every == 0:
            print(f"[iter {it:4d}] ll/token={model.ll_per_word:.4f}")

    topics_payload: Dict[str, dict] = {}
    max_topic_id = 0
    for note_id, doc in zip(note_ids, model.docs):
        path = [int(x) for x in doc.path.tolist()]
        path_offset = [p + 1 for p in path]  # reserve 0 for "no topic"
        leaf = path_offset[-1]
        topics_payload[note_id] = {"leaf": leaf, "path": path_offset}
        max_topic_id = max(max_topic_id, leaf)

    num_topics = max_topic_id + 1
    save_note_topics(args.out, topics_payload, num_topics)
    print(f"Saved note topic assignments to {args.out} (num_topics={num_topics}).")

    if args.summary:
        summary = {}
        for k in range(model.k):
            if not model.is_live_topic(k):
                continue
            words = model.get_topic_words(k, top_n=args.top_n)
            if not words:
                continue
            summary[k + 1] = [
                {"token": token, "prob": float(prob)}
                for token, prob in words
            ]
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, indent=2, sort_keys=True))
        print(f"Saved topic summary to {args.summary}.")


if __name__ == "__main__":
    main()
