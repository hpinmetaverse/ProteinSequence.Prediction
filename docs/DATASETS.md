# Data and Artifact Manifest

## Active CSV experiment

The repository contains the CSV split files used by the active train/evaluate CLI. The submitted report records these counts; the current files were also checked for row counts, length alignment, and supported symbols.

| File | Proteins | Residues | Role |
|---|---:|---:|---|
| `data/train.csv` | 5,600 | 1,168,149 | Model fitting |
| `data/val.csv` | 272 | 56,686 | Model selection |
| `data/test.csv` | 256 | 52,719 | Held-out evaluation |

All CSV rows have same-length `sequence` and `ss` fields. The sequence alphabet contains only symbols in `ACDEFGHIKLMNPQRSTVWXY`; labels contain only Q8 symbols `LTSHIGEB`. The active CLI encodes these as 21 one-hot features per residue. Test data must remain held out from training and model selection.

## Separate Princeton NPY data

`data/CB513.npy` is a Princeton-format array with shape `(514, 700, 57)`. The dataset loader extracts 21 one-hot values plus 21 PSSM values, as well as Q8/Q3 target arrays. It is available in the repository but is **not** used by the active CLI or the reported accuracy results.

## Model artifacts

`checkpoints/BiRNN_best.pt` and `checkpoints/BiLSTM_best.pt` are the project’s supplied trained checkpoints. The evaluation CLI verifies model identity and evaluates them on `data/test.csv`. Use only trusted checkpoint files; PyTorch checkpoints are serialized Python artifacts.

The included PDF files are the submitted report and presentation. `docs/amino_acid_order.txt` records the residue order associated with the supplied PSSM features.

## SHA-256 checksums

Use `shasum -a 256 <file>` (macOS) or `sha256sum <file>` (Linux) to verify files.

| File | SHA-256 |
|---|---|
| `data/train.csv` | `59de27243857b3ab96c543a2a93b125a59b3b7985ba0fc9a8e5a5101739e46f1` |
| `data/val.csv` | `74f319c80206f347af75f2f700da23995ced8d34fefafa9eac2b91a7bd3f999b` |
| `data/test.csv` | `9214ccf60f201d3ec4659800af99048f9b74089158dac8f25b22a40a8711d002` |
| `data/CB513.npy` | `afcab292ef8c8597dcffc9029552e67426605db4a0406f0e587ba371c1e2d361` |
| `checkpoints/BiRNN_best.pt` | `e6b6f89255d2121eda5458f9c188262ae0a1b98411d7911651dfb69e5d0cf511` |
| `checkpoints/BiLSTM_best.pt` | `563e032cc336dd85b1a622d893d8500ff66b26f753c13e3be01a9ffdb42c2a03` |
| `docs/project_report.pdf` | `4f06c09007c2474c1a12dd2ee02001217cee5adc2f5d826be9ae3a1cac4fa157` |
| `docs/slides111.pdf` | `94f56f7ce329211c5f9bcef86ab5aa1889d1ae66d81aafb6881e47b6b243a4ad` |
| `docs/amino_acid_order.txt` | `92e2db24c0bf96a8609ab1a0cda599091180d6581105076e8ee9e02b81e9cd40` |

## Reproducibility note

The exact CSV and checkpoint hashes are recorded so a future rerun can identify the tested artifacts. Record any regenerated or replaced split/checkpoint as a new experiment rather than silently overwriting the numbers in the README.
