# System Architecture

## Scope

This repository predicts per-residue protein secondary structure in Q8 and Q3 categories. It does not predict complete 3D coordinates. The active training and evaluation scripts use the CSV splits and 21-dimensional one-hot amino-acid features. A separate Princeton NPY dataset loader supports 42-dimensional one-hot-plus-PSSM features, but that path is not connected to the CLI training/evaluation workflow.

## Data flow

```text
CSV sequence + Q8 labels
        │
        ▼
CullPDBCSVDataset
  ├── amino acids → 21-dimensional one-hot vectors
  ├── Q8 symbols → class IDs
  └── Q8 IDs → Q3 IDs
        │
        ▼
DynamicPaddingCollator
  ├── batch-local padding
  ├── actual sequence lengths
  └── real-residue mask
        │
        ▼
BiRNN or BiLSTM
        │
        ├── Q8 logits and predictions
        └── BiLSTM auxiliary Q3 logits and predictions
```

The submitted report records 5,600 train, 272 validation, and 256 test proteins. The CSV schema is `sequence` and `ss`; sequence and label lengths must match. The collator pads feature values with 0 and labels with -1. Packed recurrent execution uses true lengths; the loss ignores target -1 and the metrics use the Boolean mask.

### Input formats

| Path | Feature columns | Input size | Used by current CLI? |
|---|---|---:|---|
| CSV (`train.csv`, `val.csv`, `test.csv`) | One-hot amino acids including X | 21 | Yes |
| Princeton NPY (`CB513.npy`) | One-hot amino acids + PSSM | 42 | No; separate loader only |

The NPY loader reads amino-acid features from columns 0–20, NoSeq from 21, Q8 labels from 22–29, Q3 labels from 31–33, PSSM values from 35–55, and ignores solvent accessibility in column 56.

## Labels

Q8 class order is `L,T,S,H,I,G,E,B`. Q3 class order is `C,H,E`.

| Q8 state | Q3 state |
|---|---|
| L, T, S | C (coil) |
| H, I, G | H (helix) |
| E, B | E (strand) |

The BiRNN derives Q3 predictions deterministically from its Q8 argmax. The BiLSTM has an auxiliary Q3 classifier; its training/evaluation `q3_preds` come from that head. The web app currently derives its displayed Q3 string from Q8. Thus the web output and the reported BiLSTM Q3 accuracy use different Q3 prediction paths; interpret the reported metric as auxiliary-head accuracy.

## Models

Both models use a linear projection, layer normalization, ReLU, and dropout before recurrent processing. The active CSV input is 21-dimensional and the projection output is 128-dimensional. Each recurrent direction has hidden size 256, giving 512 output features per residue.

### BiRNN baseline

```text
(B,L,21) → Linear(21,128) → LayerNorm → ReLU → Dropout
         → one bidirectional vanilla RNN (256 units/direction)
         → Dropout → Linear(512,8) → Q8
```

The Q3 output is obtained by mapping the predicted Q8 state. Reported parameter count: 204,808.

### Two-layer BiLSTM

```text
(B,L,21) → Linear(21,128) → LayerNorm → ReLU → Dropout
         → bidirectional LSTM layer 1 (256 units/direction)
         → Dropout → bidirectional LSTM layer 2 (256 units/direction)
         → Dropout
         ├── Linear(512,8) → Q8 head
         └── Linear(512,3) → auxiliary Q3 head
```

The separate LSTM modules allow explicit dropout between layers. Reported parameter count: 2,376,203. The NPY loader can produce 42 input features, but use of a 42-feature checkpoint in the sequence-only web app is rejected because the app does not compute PSSM profiles.

## Training and checkpoint selection

- Optimizer: Adam, learning rate 0.001, weight decay 0.00001.
- Primary objective: Q8 cross-entropy.
- BiLSTM auxiliary objective: `L_Q8 + 0.3 × L_Q3`.
- Padding targets: -1, ignored by cross-entropy.
- Gradient clipping: max norm 1.0.
- Scheduler: ReduceLROnPlateau on validation Q3, factor 0.5, patience 3.
- Early stopping: 10 epochs without validation-Q3 improvement.
- Checkpoint selection: highest validation Q3.
- Seed: 42 by default.

Checkpoints store model, optimizer, scheduler, epoch, validation score, training history, and configuration. Resume restores optimizer/scheduler state as well as model weights.

## Evaluation

Accuracy is pooled per residue across the split and excludes padding. The submitted report records the following result on 256 test proteins / 52,719 residues:

| Model | Q3 accuracy | Q8 accuracy |
|---|---:|---:|
| BiRNN | 68.35% | 56.87% |
| BiLSTM | 72.35% | 60.07% |

The BiLSTM has zero recall for the rare Q8 classes I and B in the report, so aggregate accuracy should be considered alongside per-class precision, recall, and F1. Results are from the one-hot CSV experiment, not a CB513/PSSM evaluation.

## Web application

`app.py` serves the static frontend and FastAPI endpoints. `/api/status` reports device and checkpoint availability. `/api/predict` validates a sequence, encodes it with the 21-channel alphabet, runs a cached trusted checkpoint, and returns Q8/Q3 strings and Q8 confidence. The request length is limited to 2,000 residues. The app requires a 21-input checkpoint because no PSSM-generation service is included.

For a hosted service, run Uvicorn bound to `0.0.0.0` and the platform-provided `PORT`. See the root README for container and deployment instructions.

## Known limitations

- The active models only receive one-hot amino-acid identity; no PSSM or pretrained embeddings.
- The NPY loader is not wired into the current CLI training/evaluation scripts.
- Q8 class imbalance results in very weak rare-class recall.
- The web app's Q3 display is mapped from Q8, while the BiLSTM reported Q3 metric uses the auxiliary Q3 head.
- The BiLSTM comparison also changes parameter count and adds an auxiliary objective; further ablations are needed to isolate causes of the performance difference.
