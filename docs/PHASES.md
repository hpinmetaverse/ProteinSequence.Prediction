# Project Status and Next Steps

This document reflects the current repository state. It replaces the original week-by-week plan, which described a planned NPY/PSSM experiment and web integration as if they were still upcoming tasks.

## Completed and included

- Selected and checked the CullPDB/CB6133 CSV train, validation, and test splits.
- Implemented CSV sequence/label loading, one-hot features, Q8/Q3 mapping, and length validation.
- Implemented a separate Princeton-format NPY loader for one-hot plus PSSM features.
- Implemented dynamic batch padding, sequence lengths, and residue masks.
- Implemented the BiRNN baseline and two-layer stacked BiLSTM.
- Implemented masked losses/metrics, checkpointing, resuming, and early stopping.
- Included trained checkpoints, data splits, report, and presentation in the repository.
- Implemented a FastAPI endpoint and static inference UI for sequence-only checkpoints.
- Added a Docker deployment path.

## Reported experiment

The report records results from the 21-feature CSV path on 256 held-out proteins / 52,719 residues:

| Model | Test Q3 | Test Q8 |
|---|---:|---:|
| BiRNN | 68.35% | 56.87% |
| BiLSTM | 72.35% | 60.07% |

The BiLSTM Q3 score is from its auxiliary Q3 head. Its Q8 classes I and B have zero recall in the per-class report.

## Remaining work

1. Run the automated unit suite and CI on each change.
2. Validate the Docker build and run the application on the selected hosting platform.
3. Publish the hosted URL and document environment variables and model availability.
4. Connect the NPY/PSSM loader to a separate training/evaluation command before making claims about PSSM performance.
5. Run class-imbalance mitigation and model ablations with a protected test split.
6. Add an explicit project/data license after the project owners choose terms for code, artifacts, and included datasets.
