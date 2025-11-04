"""Utilities for converting cTAKES concept CSV rows into event sequences."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

SPECIALS = {"<PAD>": 0, "<MASK>": 1}

# Map UMLS semantic groups to coarse domains expected by the Transformer
SEM_GROUP_TO_DOMAIN = {
    "CHEM": 1,  # medications / substances
    "PHYS": 0,  # physiological / measurement
    "DISO": 3,  # disorders
    "PROC": 4,  # procedures / tests
    "ANAT": 4,  # anatomical context -> observation
}
DEFAULT_DOMAIN = 5
DEFAULT_TOPIC_ID = 0

NOTE_TYPE_TO_ID = {
    "AdmissionNote": 0,
    "DischargeSummary": 1,
    "EmergencyDepartmentNote": 2,
    "InpatientNote": 3,
    "OutpatientNote": 4,
    "RadiologyReport": 5,
    "ProgressNote": 6,
    "NursingNote": 7,
}
DEFAULT_NOTE_TYPE_ID = 8


@dataclass
class Event:
    patient_id: str
    note_time: datetime | None
    code: str
    domain: int
    note_domain: int
    topic_id: int
    value: float
    order: int


def parse_doc_meta(doc_label: str) -> tuple[str, datetime | None]:
    pid_match = re.search(r"PID\.([0-9A-Za-z_-]+)", doc_label or "")
    date_match = re.search(r"DATE\.([0-9]{4}-[0-9]{2}-[0-9]{2})", doc_label or "")
    pid = pid_match.group(1) if pid_match else "UNKNOWN"
    note_time = None
    if date_match:
        try:
            note_time = datetime.fromisoformat(date_match.group(1))
        except ValueError:
            note_time = None
    return pid, note_time


def concept_code(row: pd.Series) -> str:
    rx_val = row.get("core:RxCUI")
    cui_val = row.get("core:CUI")
    rx = str(rx_val).strip() if pd.notna(rx_val) else ""
    cui = str(cui_val).strip() if pd.notna(cui_val) else ""
    if rx and rx.lower() != "nan":
        return f"RXCUI:{rx}"
    if cui and cui.lower() != "nan":
        return f"CUI:{cui}"
    text = str(row.get("core:PreferredText") or row.get("core:Text") or "").strip()
    if text:
        return f"TXT:{text[:48]}"
    return "UNK"


def concept_domain(row: pd.Series) -> int:
    sem_group = str(row.get("core:SemanticGroup") or "").upper()
    return SEM_GROUP_TO_DOMAIN.get(sem_group, DEFAULT_DOMAIN)


def note_type_from_path(path: str) -> str:
    for part in Path(path).parts[::-1]:
        if part in NOTE_TYPE_TO_ID:
            return part
    return "Other"


def should_keep(row: pd.Series) -> bool:
    polarity = str(row.get("assertion:Polarity") or "").upper()
    if polarity not in {"", "POS", "POSITIVE"}:
        return False
    uncertainty = str(row.get("assertion:Uncertainty") or "").upper()
    if uncertainty not in {"", "N"}:
        return False
    conditional = str(row.get("assertion:Conditional") or "").upper()
    if conditional not in {"", "N"}:
        return False
    subject = str(row.get("assertion:Subject") or "patient").lower()
    return subject in {"", "patient", "self"}


def extract_value(text: str | float | int | None) -> float:
    if not isinstance(text, str):
        return np.nan
    match = re.search(r"[-+]?\d+(\.\d+)?", text)
    return float(match.group(0)) if match else np.nan


def rows_to_events(
    df: pd.DataFrame,
    source_path: str | None = None,
    note_topics: Dict[str, int] | None = None,
) -> List[Event]:
    if df.empty:
        return []
    doc_label = str(df.iloc[0].get("core:Document", ""))
    pid, note_time = parse_doc_meta(doc_label)
    note_type = note_type_from_path(source_path or doc_label)
    note_domain = NOTE_TYPE_TO_ID.get(note_type, DEFAULT_NOTE_TYPE_ID)
    note_key = Path(source_path).name if source_path else doc_label
    topic_id = DEFAULT_TOPIC_ID
    if note_topics is not None:
        topic_id = note_topics.get(note_key, DEFAULT_TOPIC_ID)

    events: List[Event] = []
    for idx, (_, row) in enumerate(df.iterrows()):
        if not should_keep(row):
            continue
        code = concept_code(row)
        domain = concept_domain(row)
        value = extract_value(row.get("core:Text"))
        events.append(Event(pid, note_time, code, domain, note_domain, topic_id, value, idx))
    return events
