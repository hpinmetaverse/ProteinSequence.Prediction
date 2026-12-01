# Project Scope and Requirements

## Product summary

Protein Secondary Structure Prediction (PSSP) is a research/learning project that predicts Q8 and Q3 secondary-structure classes for each residue in an amino-acid sequence. It compares a bidirectional vanilla RNN baseline with a two-layer bidirectional LSTM. It does not predict full atomic 3D coordinates and is not a clinical decision tool.

## Implemented capabilities

| Capability | Current implementation |
|---|---|
| Train/validation/test CSV loading | `CullPDBCSVDataset` reads `sequence` and `ss` columns |
| Amino-acid representation | 21-channel one-hot encoding (20 amino acids plus X) |
| Q8/Q3 targets | Q8 DSSP class IDs; Q3 targets grouped from Q8 labels |
| Variable lengths | Batch-local padding, true lengths, and Boolean mask |
| Models | One-layer BiRNN and two-layer stacked BiLSTM |
| Training | Masked cross-entropy, Adam, gradient clipping, validation scheduler, early stopping, resumable checkpoints |
| Evaluation | Masked per-residue Q3/Q8 accuracy on CSV test split |
| NPY support | Separate loader for Princeton-format 42-feature arrays; not wired to current CLI |
| Inference UI/API | FastAPI and static browser UI; uses 21-feature checkpoints |
| Container | Docker image serves the API and UI using the included checkpoints |

## Active data contract

Training uses `data/train.csv` and `data/val.csv`. Evaluation uses `data/test.csv`. Each CSV has:

- `sequence`: amino-acid letters from the standard alphabet plus X for unknown.
- `ss`: same-length string with Q8 labels `L`, `T`, `S`, `H`, `I`, `G`, `E`, `B`.

Rows whose sequence and label lengths differ are dropped. Unsupported Q8 labels raise a data error. Sequences of different lengths are padded only within each batch; padding is excluded from the recurrent calculation, loss, and metrics.

The active CSV pipeline has 21 input values per residue. `data/CB513.npy` is a separate Princeton layout with 21 one-hot and 21 PSSM input values. PSSM training/evaluation is not part of the reported experiment.

## Reported result

The submitted report records a held-out CSV test split of 256 proteins and 52,719 residues:

| Model | Q3 accuracy | Q8 accuracy |
|---|---:|---:|
| BiRNN | 68.35% | 56.87% |
| BiLSTM | 72.35% | 60.07% |

The BiLSTM Q3 score uses its auxiliary Q3 head. The web UI currently displays a Q3 string mapped from Q8. The Q8 rare classes I and B have zero recall in the report, so aggregate accuracy does not imply balanced performance across classes.

## Out of scope / next work

- Connect the 42-feature NPY loader to training/evaluation and run a separate PSSM experiment.
- Evaluate on an additional independently curated, homology-aware benchmark.
- Improve and report performance for rare Q8 classes.
- Perform ablations to isolate the effects of recurrent cell type, depth, and auxiliary loss.
- Verify the container on the intended hosting provider and publish the hosted URL when available.

## Reproducibility contract

Use the supplied split files and checkpoints for the reported evaluation. Keep train, validation, and test roles separate. Record model, checkpoint, dataset split, seed, package versions, and test metrics for new experiments. Do not describe the supplied CB513 NPY file as the active test set for the current reported scores.
