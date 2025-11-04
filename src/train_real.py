#!/usr/bin/env python3
"""Train the time-aware Transformer on patient timelines."""

from __future__ import annotations

import argparse
import glob
import pickle
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from tqdm.auto import trange

from .ctakes_to_events import rows_to_events
from .dataset import build_vocab, load_vocab, pack_events, save_vocab
from .topic_utils import load_note_topics
from models.time_alibi_transformer_jax import (
    adamw_init,
    adamw_step,
    init_model,
    loss_and_grads,
    model_forward,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train time-aware Transformer on cTAKES concept timelines.")
    parser.add_argument("--data-glob", default="data/*concept*.csv", help="Glob pattern for *_concepts.csv files.")
    parser.add_argument("--vocab", type=Path, default=Path("artifacts/vocab.json"), help="Vocabulary JSON path.")
    parser.add_argument("--note-topics", type=Path, help="Optional note->topic mapping JSON.")
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--mask-prob", type=float, default=0.15)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--tau", type=float, default=24.0)
    parser.add_argument("--save-params", type=Path, help="Where to save the trained checkpoint (pickle).")
    return parser.parse_args()


def load_patient_streams(pattern: str, note_topics: Dict[str, int] | None = None) -> List[List]:
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise SystemExit("No CSV files matched the provided glob.")
    per_patient: Dict[str, List] = defaultdict(list)
    for path in paths:
        df = pd.read_csv(path)
        events = rows_to_events(df, source_path=path, note_topics=note_topics)
        if not events:
            continue
        pid = events[0].patient_id
        per_patient[pid].extend(events)
    streams = []
    for events in per_patient.values():
        events.sort(key=lambda e: (e.note_time or datetime.min, e.order))
        streams.append(events)
    if not streams:
        raise SystemExit("No events generated from input data.")
    return streams


def main() -> None:
    args = parse_args()
    note_topics = None
    num_topics = 1
    if args.note_topics:
        note_topics, num_topics = load_note_topics(args.note_topics)

    streams = load_patient_streams(args.data_glob, note_topics=note_topics)

    vocab_path = args.vocab
    if vocab_path.exists():
        vocab = load_vocab(vocab_path)
    else:
        vocab = build_vocab(streams)
        save_vocab(vocab, vocab_path)

    vocab_size = max(vocab.values()) + 1
    max_note_domain = max(event.note_domain for stream in streams for event in stream) + 1
    params, n_heads = init_model(
        jax.random.PRNGKey(0),
        vocab_size,
        n_domains=6,
        n_note_domains=max_note_domain,
        n_topics=num_topics,
        d_model=256,
        n_layers=4,
        n_heads=4,
        d_ff=768,
        tau=args.tau,
    )

    opt, m, v = adamw_init(params, lr=args.lr, wd=args.weight_decay)
    rng = jax.random.PRNGKey(42)
    np_rng = np.random.default_rng(0)

    progress = trange(1, args.steps + 1, desc="Training", ncols=100)
    for step in progress:
        idx = np_rng.integers(0, len(streams))
        batch_np = pack_events(streams[idx], vocab, max_len=args.max_len, mask_prob=args.mask_prob, rng=np_rng)
        batch = {k: jnp.array(v) for k, v in batch_np.items()}

        rng, sub = jax.random.split(rng)
        loss, grads = loss_and_grads(params, n_heads, batch, sub, True, args.dropout)
        params, opt, m, v = adamw_step(params, grads, opt, m, v)

        if step % 100 == 0 or step == args.steps:
            logits = model_forward(params, n_heads, batch, sub, train=False, dropout_rate=0.0)
            preds = jnp.argmax(logits, axis=-1)
            mask = batch["mem_targets"] != -1
            correct = jnp.logical_and(preds == batch["mem_targets"], mask)
            accuracy = float(jnp.sum(correct) / jnp.maximum(1, jnp.sum(mask)))
            progress.set_postfix({"loss": f"{float(loss):.4f}", "mem_acc": f"{accuracy:.3f}"}, refresh=False)

    if args.save_params:
        payload = {"params": jax.tree_util.tree_map(np.array, params), "n_heads": n_heads}
        args.save_params.parent.mkdir(parents=True, exist_ok=True)
        with args.save_params.open("wb") as f:
            pickle.dump(payload, f)
        print(f"Saved parameters to {args.save_params}")


if __name__ == "__main__":
    main()
