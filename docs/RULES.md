# Engineering Standards

## Python and dependencies

- Support Python 3.10 and newer.
- Keep runtime dependencies in `setup.py`; development tools belong in the `dev` extra.
- Use absolute imports from the `src` package.
- Add type hints to public functions and docstrings to public APIs.
- Run `ruff check app.py src scripts tests`, `python -m compileall`, and `pytest` before merging.

## Data contracts

- The active CLI consumes CSV rows with `sequence` and same-length `ss` strings.
- The CSV input representation is 21-dimensional one-hot amino acids (20 standard residues plus X).
- The separate Princeton NPY representation uses 42 input features (21 one-hot plus 21 PSSM); it is not the current CLI experiment.
- Reject unsupported Q8 labels. Unknown amino-acid symbols are encoded as X.
- Preserve train/validation/test split boundaries. Do not use test results to tune the model.
- Pad only within a batch. Keep lengths, `-1` padded labels, and the Boolean real-residue mask aligned.
- Exclude padding from recurrent computation, losses, and metrics.

## Model and training behavior

- Keep model inputs and output tensor shapes documented: `(B,L,input_dim)` to Q8 logits `(B,L,8)` and optional Q3 logits `(B,L,3)`.
- Do not change the Q8 class order or Q8→Q3 mapping without updating data encoding, model tests, UI labels, and documentation together.
- Use `model.train()` for training and `model.eval()` plus inference/no-grad context for evaluation.
- Apply gradient clipping before optimizer updates.
- Select checkpoints on validation metrics and preserve optimizer/scheduler state when resumable training is required.
- Treat model checkpoints as trusted pickle-based artifacts; do not load user-uploaded checkpoint files in a public service.

## Testing

- Keep unit tests deterministic and small; use synthetic inputs for tensor/model behavior.
- Test dataset input validation and class mapping with temporary CSV fixtures.
- Run the complete pytest suite in CI and locally before pushing.

## Repository hygiene

- Keep user-facing setup and deployment steps in the README and deployment docs.
- Keep architecture docs consistent with the active 21-feature CSV route and separately label the 42-feature NPY path.
- Do not commit credentials, environment files, generated logs, or local virtual environments.
- Large benchmark assets and checkpoints are intentionally tracked in this repository; verify their source and size before replacing them.
