"""Helper functions for handling HLDA note topic assignments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple


def load_note_topics(path: Path) -> Tuple[Dict[str, int], int]:
    data = json.loads(path.read_text())
    topics = data.get("topics", {})
    mapping: Dict[str, int] = {}
    for note, payload in topics.items():
        leaf = payload.get("leaf", 0)
        if isinstance(leaf, int) and leaf >= 0:
            mapping[note] = leaf
    num_topics = data.get("num_topics")
    if not isinstance(num_topics, int) or num_topics < 1:
        num_topics = max(mapping.values(), default=0) + 1
    return mapping, num_topics


def save_note_topics(path: Path, payload: Dict[str, dict], num_topics: int) -> None:
    out = {"topics": payload, "num_topics": int(num_topics)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, sort_keys=True))
