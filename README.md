# Protein Secondary Structure Prediction (PSSP)

> **JUET Major Project** | Harsh Vardhan Chauhan · Himanshu Sandip Patil · Rudransh Srivastava  
> **Supervisor**: Dr. Ajay Kumar

An end-to-end deep learning pipeline for predicting protein secondary structure in **8-state (Q8)** and **3-state (Q3)** categories from amino acid sequences, using **Bidirectional RNN** (baseline) and **2-layer stacked Bidirectional LSTM** (enhanced model).

---

## Project Structure

```
major 1/
├── docs/
│   ├── PRD.md            # Product Requirements Document
│   ├── ARCHITECTURE.md   # System architecture & model design
│   ├── PHASES.md         # Weekwise development plan
│   └── RULES.md          # Engineering & coding standards
├── src/
│   ├── models/
│   │   ├── base_model.py # Abstract base class + Q8→Q3 mapping
│   │   ├── bi_rnn.py     # Baseline Bidirectional RNN
│   │   └── bi_lstm.py    # 2-layer stacked Bidirectional LSTM
│   ├── data/
│   │   ├── dataset.py    # CullPDB / CB513 PyTorch Dataset
│   │   └── collator.py   # Dynamic batch padding collator
│   └── utils/
│       ├── metrics.py    # Q3/Q8 accuracy, F1, confusion matrix
│       └── trainer.py    # Training loop with checkpointing
├── configs/
│   ├── bi_rnn_config.yaml
│   └── bi_lstm_config.yaml
├── scripts/
│   ├── train.py          # CLI training entry point
│   └── evaluate.py       # Test-set evaluation entry point
├── data/                 # Supplied CSV splits and CB513 NPY data
├── checkpoints/          # Supplied Bi-RNN and BiLSTM checkpoints
├── explanation.md        # Model, training, and evaluation rationale
└── tests/
    ├── test_models.py
    ├── test_dataset.py
    └── test_metrics.py
```

---

## Setup

```bash
# Create environment
conda create -n pssp python=3.10
conda activate pssp

# Install dependencies
pip install torch torchvision numpy scikit-learn pyyaml pytest matplotlib seaborn

# Install project as editable package
pip install -e .
```

---

## Data

The repository includes `data/train.csv`, `data/val.csv`, and `data/test.csv`.
Each has `sequence` and `ss` columns, where `sequence` is an amino-acid sequence
and `ss` is its same-length Q8 DSSP label string (`L`, `T`, `S`, `H`, `I`, `G`,
`E`, `B`). The Princeton-format `data/CB513.npy` is also included and supported
by the separate `ProteinDataset` loader; it is not read by the current
`scripts/train.py` or `scripts/evaluate.py` CSV workflow. The active CLI models
use 21-dimensional one-hot features; the NPY loader provides 42 features from
one-hot amino acids plus PSSM values for future experiments.

---

## Training

```bash
# Train 2-layer Bi-LSTM (recommended)
python scripts/train.py --model bi_lstm

# Train Bi-RNN baseline
python scripts/train.py --model bi_rnn

# Custom hyperparameters
python scripts/train.py --model bi_lstm --max_epochs 30 --batch_size 16 --hidden_dim 512

# Resume training from an existing checkpoint
python scripts/train.py --model bi_rnn --max_epochs 50 \
    --resume checkpoints/BiRNN_best.pt
```

Checkpoints are saved to `checkpoints/{model_name}_best.pt`.  
Training history is saved to `logs/{model_name}_history.json`.
The supplied `checkpoints/BiRNN_best.pt` and `checkpoints/BiLSTM_best.pt` can be
used directly for evaluation and inference.

## Test-set Evaluation

Evaluate a trained checkpoint on `data/test.csv`:

```bash
python scripts/evaluate.py --model bi_rnn \
    --checkpoint checkpoints/BiRNN_best.pt

python scripts/evaluate.py --model bi_lstm \
    --checkpoint checkpoints/BiLSTM_best.pt
```

The evaluator reports masked per-residue Q3 and Q8 accuracy. The `--model`
arguments must match the model architecture used to create the checkpoint.

## Web frontend

The project includes a FastAPI app for interactive, residue-level prediction.
Train a model (or provide a checkpoint), then start the app:

```bash
pip install -e .
python scripts/train.py --model bi_lstm
uvicorn app:app --reload
```

Open http://127.0.0.1:8000 and paste a sequence using standard amino acid
letters (plus `X` for unknown). The interface displays predicted Q8 and Q3
states per residue, Q8 confidence, and a downloadable CSV. Q3 is derived from
the predicted Q8 state using the DSSP mapping shown in the interface.

The app looks for `checkpoints/BiLSTM_best.pt` and `checkpoints/BiRNN_best.pt`.
For checkpoints elsewhere, set `PSSP_BI_LSTM_CHECKPOINT` or
`PSSP_BI_RNN_CHECKPOINT` to the checkpoint path before starting Uvicorn.

## Final Test Metrics

The final checkpoints were evaluated on the independent `data/test.csv` split,
containing 256 proteins:

| Model | Test Q3 Accuracy | Test Q8 Accuracy |
|-------|-----------------:|-----------------:|
| Bi-RNN | 68.35% | 56.87% |
| BiLSTM | 72.35% | 60.07% |

The BiLSTM improves over the Bi-RNN by 4.00 percentage points on Q3 and 3.20
percentage points on Q8. These values match the submitted report's re-evaluation
of the supplied checkpoints; the earlier README values referred to an older
Bi-RNN checkpoint.

---

## Testing

```bash
# Run all unit tests (no dataset files required)
pytest tests/ -v

# Run specific test module
pytest tests/test_models.py -v
```

---

## Model Architecture Summary

| Component | Bi-RNN (Baseline) | Bi-LSTM (Enhanced) |
|-----------|-------------------|---------------------|
| Input | (B, L, 21) | (B, L, 21) |
| Embedding | Linear(42→128) + LN + ReLU | Linear(42→128) + LN + ReLU |
| Recurrent | 1× Bi-RNN (hidden=256) | 2× Bi-LSTM (hidden=256) |
| Output dim | 512 | 512 |
| Q8 head | Linear(512→8) | Linear(512→8) |
| Q3 head | None (via mapping) | Linear(512→3) auxiliary |
| Parameters | 204,808 | 2,376,203 |
| Dropout | 0.3 | 0.3 |

---

## Q8 → Q3 Class Mapping (DSSP)

| Q8 Class | Full Name | Q3 Class |
|----------|-----------|----------|
| L | Loop / Irregular | C (Coil) |
| T | Turn | C (Coil) |
| S | Bend | C (Coil) |
| H | Alpha-Helix | H (Helix) |
| I | Pi-Helix | H (Helix) |
| G | 3-10 Helix | H (Helix) |
| E | Beta-Strand | E (Strand) |
| B | Beta-Bridge | E (Strand) |
