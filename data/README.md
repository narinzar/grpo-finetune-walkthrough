# data/

Generated math dataset lives here. Nothing is committed except this file.

Run `python scripts/00_make_data.py` to populate:

- `train.jsonl` - training items, one JSON object per line with
  `{"prompt": ..., "answer": <float>, "template": ...}`.
- `eval.jsonl`  - held-out eval split in the same format.

Each item is a procedurally generated arithmetic word problem with an exact
numeric ground-truth answer, so the reward is verifiable.
