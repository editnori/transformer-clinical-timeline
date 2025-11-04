#!/usr/bin/env python3
"""Evaluate masked-event accuracy on held-out concept notes."""

from __future__ import annotations

import argparse
import glob
import json
import pickle
from pathlib import Path
from typing import Dict, List

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .ctakes_to_events import rows_to_events
from .dataset import iter_window_slices, load_vocab, window_to_batch
from .topic_utils import load_note_topics
from models.time_alibi_transformer_jax import model_forward


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Masked-event evaluation over concept notes.")
    parser.add_argument("--data-glob", required=True, help="Glob pattern for *_concepts.csv files.")
    parser.add_argument("--vocab", type=Path, required=True, help="Vocabulary JSON path.")
    parser.add_argument("--params", type=Path, required=True, help="Model checkpoint pickle.")
    parser.add_argument("--note-topics", type=Path, help="Optional note->topic mapping JSON.")
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--mask-prob", type=float, default=0.15)
    parser.add_argument("--tau", type=float, default=24.0)
    parser.add_argument("--ablate-time", action="store_true", help="Zero dt_to_now during evaluation.")
    return parser.parse_args()


def load_patient_streams(pattern: str, note_topics: Dict[str, int] | None = None) -> List[List]:
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise SystemExit("No CSV files matched the provided glob.")
    per_patient: Dict[str, List] = {}
    for path in paths:
        df = pd.read_csv(path)
        events = rows_to_events(df, source_path=path, note_topics=note_topics)
        if not events:
            continue
        pid = events[0].patient_id
        per_patient.setdefault(pid, []).extend(events)
    streams = []
    for events in per_patient.values():
        events.sort(key=lambda e: (e.note_time or pd.Timestamp.min.to_pydatetime(), e.order))
        streams.append(events)
    if not streams:
        raise SystemExit("No events produced from the provided files.")
    return streams


def load_checkpoint(path: Path):
    payload = pickle.loads(path.read_bytes())
    params = jax.tree_util.tree_map(jnp.array, payload["params"])
    n_heads = payload["n_heads"]
    return params, n_heads


def main() -> None:
    args = parse_args()
    vocab = load_vocab(args.vocab)
    note_topics = None
    if args.note_topics:
        note_topics, _ = load_note_topics(args.note_topics)
    streams = load_patient_streams(args.data_glob, note_topics=note_topics)
    params, n_heads = load_checkpoint(args.params)

    rng = jax.random.PRNGKey(0)
    np_rng = np.random.default_rng(1234)
    total_masked = 0
    total_correct = 0

    for stream in tqdm(streams, desc="Evaluating"):
        for window in iter_window_slices(stream, args.max_len, args.stride):
            batch_np = window_to_batch(window, vocab, args.mask_prob, np_rng, args.max_len)
            batch = {k: jnp.array(v) for k, v in batch_np.items()}
            if args.ablate_time:
                batch["dt_to_now"] = jnp.zeros_like(batch["dt_to_now"])
            rng, sub = jax.random.split(rng)
            logits = model_forward(params, n_heads, batch, sub, train=False, dropout_rate=0.0)
            preds = jnp.argmax(logits, axis=-1)
            mask = batch["mem_targets"] != -1
            correct = jnp.logical_and(preds == batch["mem_targets"], mask)
            total_masked += int(jnp.sum(mask))
            total_correct += int(jnp.sum(correct))

    accuracy = total_correct / max(1, total_masked)
    print(json.dumps({"masked_accuracy": accuracy, "masked_tokens": total_masked}, indent=2))


if __name__ == "__main__":
    main()
