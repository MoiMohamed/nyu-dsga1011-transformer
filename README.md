# Decoder-only Transformer (DS-GA 1011)

Graduate coursework for NYU DS-GA 1011. The assignment is adapted from Stanford CS336. The model components in `student/` are my implementation. Setup notes from the course are in `COURSE_README.md`. The Stanford copyright notice is in `LICENSE`.

## What to read

- [`student/modules.py`](student/modules.py) — the model. Includes linear and embedding layers, RMSNorm, RoPE, SwiGLU, multi-head self-attention, Transformer blocks, cross-entropy, AdamW, gradient clipping, and the learning-rate schedule.
- [`student/decode.py`](student/decode.py) — loads `student/model.pth` and generates text with temperature and top-p sampling.
- [`student/train.py`](student/train.py) — training loop on the provided TinyStories validation tokens.

The rest of the repository is the course harness: tests, pre-tokenized data, and data-loading helpers.
