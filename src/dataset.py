"""Batching helpers for converting events into Transformer-ready tensors."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np

from .ctakes_to_events import Event, SPECIALS


def build_vocab(event_lists: Sequence[Sequence[Event]], min_freq: int = 1) -> Dict[str, int]:
    freq: Counter[str] = Counter()
    for events in event_lists:
        for event in events:
            freq[event.code] += 1
    vocab: Dict[str, int] = {}
    for token in SPECIALS:
        vocab[token] = len(vocab)
    for token, count in freq.most_common():
        if count < min_freq or token in vocab:
            continue
        vocab[token] = len(vocab)
    return vocab


def save_vocab(vocab: Dict[str, int], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(vocab, indent=2, sort_keys=True))


def load_vocab(path: Path) -> Dict[str, int]:
    return json.loads(path.read_text())


def window_to_batch(
    window: Sequence[Event],
    vocab: Dict[str, int],
    mask_prob: float,
    rng: np.random.Generator,
    max_len: int,
) -> Dict[str, np.ndarray]:
    T = min(len(window), max_len)
    tokens = np.zeros((max_len,), dtype=np.int32)
    domains = np.zeros((max_len,), dtype=np.int32)
    note_domains = np.zeros((max_len,), dtype=np.int32)
    topic_ids = np.zeros((max_len,), dtype=np.int32)
    values = np.full((max_len,), np.nan, dtype=np.float32)
    dt_to_now = np.zeros((max_len,), dtype=np.float32)
    attn_mask = np.zeros((max_len,), dtype=np.float32)

    reference_time = window[-1].note_time
    for i, event in enumerate(window[:T]):
        tokens[i] = vocab.get(event.code, len(vocab))
        domains[i] = int(event.domain)
        note_domains[i] = int(event.note_domain)
        topic_ids[i] = int(event.topic_id)
        values[i] = np.float32(event.value) if event.value == event.value else np.nan
        if reference_time and event.note_time:
            delta = reference_time - event.note_time
            dt_to_now[i] = np.float32(delta.total_seconds() / 3600.0)
        else:
            dt_to_now[i] = 0.0
        attn_mask[i] = 1.0

    mem_targets = np.full((max_len,), -1, dtype=np.int32)
    if T > 0:
        mask_sel = np.zeros((max_len,), dtype=bool)
        mask_sel[:T] = rng.random(T) < mask_prob
        mem_targets = np.where(mask_sel, tokens, -1)
        replace_mask = mask_sel & (rng.random(max_len) < 0.8)
        tokens[replace_mask] = SPECIALS["<MASK>"]
        random_mask = mask_sel & ~replace_mask & (rng.random(max_len) < 0.5)
        tokens[random_mask] = rng.integers(2, len(vocab), size=random_mask.sum(), dtype=np.int32)

    return {
        "tokens": tokens[None, :],
        "domains": domains[None, :],
        "note_domains": note_domains[None, :],
        "topic_ids": topic_ids[None, :],
        "values": values[None, :],
        "dt_to_now": dt_to_now[None, :],
        "attn_mask": attn_mask[None, :],
        "mem_targets": mem_targets[None, :],
    }


def pack_events(
    events: Sequence[Event],
    vocab: Dict[str, int],
    max_len: int = 256,
    mask_prob: float = 0.15,
    rng: np.random.Generator | None = None,
) -> Dict[str, np.ndarray]:
    rng = rng or np.random.default_rng()
    if not events:
        raise ValueError("Cannot pack an empty event sequence.")
    if len(events) <= max_len:
        window = events
    else:
        max_start = len(events) - max_len
        start = int(rng.integers(0, max_start + 1))
        window = events[start : start + max_len]
    return window_to_batch(window, vocab, mask_prob, rng, max_len)


def iter_window_slices(events: Sequence[Event], max_len: int, stride: int | None = None) -> Iterable[Sequence[Event]]:
    if not events:
        return
    stride = stride or max_len
    if len(events) <= max_len:
        yield events
        return
    start = 0
    n = len(events)
    while start < n:
        end = min(start + max_len, n)
        window = events[start:end]
        if not window:
            break
        yield window
        if end == n:
            break
        start += stride
