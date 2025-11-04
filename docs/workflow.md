# Clinical Timeline Modeling Workflow

1. **Build Vocabulary**
   ```bash
   python -m src.build_vocab /path/to/concept_csvs --out artifacts/vocab.json
   ```

2. **Fit HLDA Topics**
   ```bash
   python -m src.hlda_topics \
     --data-glob "/path/to/*/concepts/*_concepts.csv" \
     --depth 3 --iters 200 \
     --out artifacts/note_topics.json \
     --summary artifacts/hlda_summary.json
   ```
   Topic ids are offset by +1 (0 reserved for "no topic").

3. **Train Transformer**
   ```bash
   python -m src.train_real \
     --data-glob "/path/to/InpatientNote/concepts/*_concepts.csv" \
     --vocab artifacts/vocab.json \
     --note-topics artifacts/note_topics.json \
     --steps 50000 --max-len 256 --dropout 0.1 --tau 24 \
     --save-params artifacts/model.ckpt
   ```

4. **Evaluate**
   ```bash
   python -m src.eval \
     --data-glob "/path/to/DischargeSummary/concepts/*_concepts.csv" \
     --vocab artifacts/vocab.json \
     --params artifacts/model.ckpt \
     --note-topics artifacts/note_topics.json \
     --max-len 256 --stride 128 --mask-prob 0.15 --tau 24
   ```
   Use `--ablate-time` to zero `dt_to_now` and gauge the ALiBi-time effect.

## Repository Layout

```
transformer-clinical-timeline/
├─ README.md
├─ docs/workflow.md
├─ models/time_alibi_transformer_jax.py
├─ src/
│  ├─ build_vocab.py
│  ├─ ctakes_to_events.py
│  ├─ dataset.py
│  ├─ eval.py
│  ├─ hlda_topics.py
│  ├─ topic_utils.py
│  └─ train_real.py
├─ requirements.txt
└─ artifacts/  (ignored)
```

Artifacts (`artifacts/`, `data/`) are ignored by git. Adjust mappings in `ctakes_to_events.py` if your CSV schema differs.
