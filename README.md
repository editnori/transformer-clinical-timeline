# Transformer Clinical Timeline

This project pairs hierarchical topic modeling (HLDA) with a time-aware Transformer to learn masked-event representations from cTAKES concept timelines.

## Features

- **Hierarchical LDA preprocessing** (`src/hlda_topics.py`): discovers multi-level topics across note concept bags and assigns each note to a leaf topic id.
- **Time-aware Transformer** (`models/time_alibi_transformer_jax.py`): ingests concept, domain, note-type, topic, and numeric embeddings while using ALiBi-time to impose learned recency penalties during masked event modeling.
- **Training / Evaluation CLI** (`src/train_real.py`, `src/eval.py`): train on patient timelines and compute masked accuracy with optional time-ablation diagnostics.
- **Utilities**: vocabulary builder, dataset batching with random windows, topic mapping helpers.

## Quickstart

1. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
2. Build a vocabulary from cTAKES `*_concepts.csv` files:
   ```bash
   python -m src.build_vocab /path/to/csvs --out artifacts/vocab.json
   ```
3. Fit HLDA topics (optional but recommended):
   ```bash
   python -m src.hlda_topics \
     --data-glob "/path/to/*/concepts/*_concepts.csv" \
     --depth 3 --iters 200 \
     --out artifacts/note_topics.json \
     --summary artifacts/hlda_summary.json
   ```
4. Train the Transformer:
   ```bash
   python -m src.train_real \
     --data-glob "/path/to/InpatientNote/concepts/*_concepts.csv" \
     --vocab artifacts/vocab.json \
     --note-topics artifacts/note_topics.json \
     --steps 50000 --max-len 256 --dropout 0.1 --tau 24 \
     --save-params artifacts/model.ckpt
   ```
5. Evaluate on held-out notes:
   ```bash
   python -m src.eval \
     --data-glob "/path/to/DischargeSummary/concepts/*_concepts.csv" \
     --vocab artifacts/vocab.json \
     --params artifacts/model.ckpt \
     --note-topics artifacts/note_topics.json \
     --max-len 256 --stride 128 --mask-prob 0.15 --tau 24
   ```

See `docs/workflow.md` for the full workflow.

## License

MIT
