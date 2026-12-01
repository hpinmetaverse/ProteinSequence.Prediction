# Himanshu’s Viva Prep: Dataset Selection and Preprocessing

This guide focuses only on the contribution assigned to Himanshu in the project slides: **dataset selection and designing the data preprocessing pipeline**. It starts from the basics and connects each concept to the repository code.

## 1. A short answer to memorize

> “My contribution focused on selecting the datasets and designing the preprocessing flow. The active training pipeline reads CullPDB CSV files containing an amino-acid sequence and its DSSP labels. It checks that the sequence and label lengths match, converts each amino acid into a 21-dimensional one-hot vector, and maps DSSP Q8 labels to class indices. Q3 labels are derived by grouping Q8 into coil, helix, and strand. Since proteins have different lengths, the collator pads each batch to its longest sequence and returns lengths and a mask so padding is excluded from model computation and evaluation. The project also has a separate CB513 NPY loader that can combine one-hot features with PSSM values, but the reported models use the CSV route with 21 features.”

Only say that you personally implemented a particular function if that is true. If your role was selecting/designing, use “I designed the preprocessing approach; the repository implements it in these modules.”

## 2. Start with the biology

A protein is a chain of amino-acid **residues**. The amino-acid order is called its primary sequence. A secondary-structure label describes a local structural pattern at a residue, such as part of a helix, strand, turn, or irregular region. This project predicts a secondary-structure label for every residue; it does not predict the complete 3D coordinates of the protein.

The dataset’s ground-truth structure labels use DSSP’s eight states, called **Q8**:

| Q8 symbol | Meaning | Q3 group |
|---|---|---|
| L | Loop / irregular | C: coil |
| T | Turn | C: coil |
| S | Bend | C: coil |
| H | Alpha helix | H: helix |
| I | Pi helix | H: helix |
| G | 3-10 helix | H: helix |
| E | Beta strand | E: strand |
| B | Beta bridge | E: strand |

Q3 is the coarser form made by grouping Q8 states: `L/T/S → C`, `H/I/G → H`, and `E/B → E`.

## 3. Dataset selection and splits

The submitted report describes the active CSV data splits as:

| Split | Protein sequences | Purpose |
|---|---:|---|
| Train | 5,600 | Learn model parameters from examples |
| Validation | 272 | Monitor training and select the best checkpoint |
| Test | 256 | Final held-out evaluation |

The report gives 1,277,554 residues across the three splits. Training data teaches the model. Validation data supports decisions during training. Test data should be kept separate until final evaluation, so it remains an unbiased check on generalization.

The CSV files have two required columns:

- `sequence`: amino-acid symbols, one character per residue.
- `ss`: the corresponding Q8 DSSP symbol for each residue.

There must be one structure label per sequence position. The loader removes rows where sequence and label lengths differ, because the residue-to-label alignment would be invalid.

## 4. How the sequence becomes model input

Neural networks need numeric tensors rather than letters. The CSV loader uses **one-hot encoding** over this 21-symbol alphabet:

```text
ACDEFGHIKLMNPQRSTVWXY
```

That is the 20 standard amino acids plus `X` for unknown/ambiguous residues. Each residue becomes a vector containing one `1` and twenty `0`s. For example, if A is at index zero, A is `[1,0,0,...]`; C is `[0,1,0,...]`.

The alphabet order matters. If training encodes C in one channel but inference treats that channel as D, the model receives the wrong meaning. One-hot encoding also has a limitation: it identifies the amino acid but does not express similarities between amino acids.

### Q8 and Q3 label encoding

The CSV loader maps Q8 symbols to integers in this order:

```text
L=0, T=1, S=2, H=3, I=4, G=5, E=6, B=7
```

It then derives Q3 labels using the fixed mapping:

```text
Q8 IDs 0,1,2 → Q3 C (coil, ID 0)
Q8 IDs 3,4,5 → Q3 H (helix, ID 1)
Q8 IDs 6,7   → Q3 E (strand, ID 2)
```

For a protein of length `N`, the loader returns features with shape `(N, 21)`, Q8 labels with shape `(N,)`, and Q3 labels with shape `(N,)`.

## 5. Different protein lengths: padding and masks

Proteins do not all have the same number of residues, but a batch tensor must be rectangular. The project pads each batch only to the length of its longest protein. For example, lengths 3 and 5 become a batch with shape `(2, 5, 21)`. The last two positions of the shorter protein are padding.

The collator returns five things:

1. `features_padded`: feature matrix for each padded sequence position; padding features are zero.
2. `q8_labels_padded`: Q8 class targets; padding targets are `-1`.
3. `q3_labels_padded`: Q3 class targets; padding targets are `-1`.
4. `lengths`: original protein lengths.
5. `mask`: `True` at real residues and `False` at padding.

Lengths let packed RNN/LSTM computation skip padded tails. The `-1` label is ignored by cross-entropy. The mask excludes padding from accuracy and other metrics. All three details matter: zero padding alone does not automatically tell every part of the pipeline to ignore it.

## 6. The 21-feature and 42-feature distinction

- **21 features:** one-hot amino-acid identity only. This is the active CSV training and evaluation path.
- **42 features:** 21 one-hot values concatenated with 21 PSSM values. PSSM (position-specific scoring matrix) represents evolutionary patterns across related sequences.

The repository has a separate Princeton-format `ProteinDataset` loader for CB513 NPY data that extracts these 42 features. The submitted report identifies this as a future PSSM experiment; the reported trained checkpoints use CSV data and 21 one-hot features. Therefore, do not say that the reported accuracy demonstrates a benefit from PSSM or that CB513 NPY was the active test set.

The supplied `amino_acid_order.txt` matters when interpreting PSSM channels. Before combining any PSSM values with one-hot features, the PSSM channel order must match the order used to produce those columns. The current CSV path uses the explicit alphabet mapping in `dataset.py`.

## 7. Your code map

| What to explain | Code location |
|---|---|
| Amino-acid alphabet and Q8/Q3 mappings | [`src/data/dataset.py`](../src/data/dataset.py#L51) |
| CSV loading, length check, one-hot encoding, label creation | [`CullPDBCSVDataset`](../src/data/dataset.py#L102) |
| Separate 42-feature NPY/CB513 loader | [`ProteinDataset`](../src/data/dataset.py#L207) |
| Padding, lengths, and Boolean mask | [`src/data/collator.py`](../src/data/collator.py#L32) |
| CLI selection of 21 input features | [`scripts/train.py`](../scripts/train.py#L89) |
| Packed sequences in the recurrent model | [`src/models/bi_rnn.py`](../src/models/bi_rnn.py#L154) |
| Padding ignored in metrics | [`src/utils/metrics.py`](../src/utils/metrics.py#L20) |

The key implementation detail is that model classes default to an input size of 42, but `scripts/train.py` explicitly sets `INPUT_DIM_CSV`, which is 21. Explain the active CLI setting when asked which representation produced the reported results.

## 8. Likely viva questions

### “What was your contribution?”

> “My assigned area was dataset selection and the preprocessing design. I focused on how sequence and labels are checked and represented, how Q8 labels map to Q3, and how variable-length proteins are batched without letting padding affect the results.”

### “Why do sequence and label lengths need to match?”

> “The task predicts one label per residue. If the two strings have different lengths, labels cannot be aligned correctly with residues, so that row is discarded.”

### “Why use one-hot encoding?”

> “Amino acids are categories. One-hot encoding represents each category with its own channel and avoids assigning a misleading numeric order to the symbols.”

### “Why have an X channel?”

> “X represents an unknown or ambiguous amino acid, allowing a sequence with an uncertain residue to have a valid feature representation.”

### “Why derive Q3 from Q8?”

> “Q3 is a standard coarser grouping of the eight DSSP labels. The mapping is deterministic: loops, turns, and bends become coil; the three helix states become helix; and strand/bridge become strand.”

### “Why is padding needed?”

> “A batch is a rectangular tensor, while protein lengths vary. Padding makes the lengths compatible for batching. The collator pads only to the longest sequence in that batch to reduce wasted computation.”

### “What stops padding from changing the result?”

> “The recurrent model receives true lengths and packs sequences. Padded labels use -1, which cross-entropy ignores, and the Boolean mask excludes padding from metrics.”

### “What is PSSM, and did your reported model use it?”

> “PSSM summarizes evolutionary patterns at each protein position. The repository supports it through a separate 42-feature NPY loader, but the reported CLI models use 21-feature one-hot CSV input.”

### “Why are there train, validation, and test sets?”

> “Training fits parameters, validation guides model selection, and the held-out test split provides the final performance estimate.”

### “What is a limitation of your preprocessing?”

> “One-hot encoding does not represent biochemical similarity between residues. Also, the active model does not use PSSM evolutionary features, even though a separate loader supports them.”

## 9. A code walkthrough in your own words

> “In `dataset.py`, the CSV dataset reads `sequence` and `ss`, removes rows with mismatched lengths, maps amino acids to one-hot feature channels, and maps DSSP symbols to Q8 and Q3 integer labels. A dataset item is one protein, so its sequence length can differ from other items. `collator.py` pads a batch to its local maximum length and returns lengths and a real-residue mask. `train.py` uses `INPUT_DIM_CSV=21`, so this is the representation used for the active experiment. The model uses the lengths to pack the sequence, while the trainer and metrics ignore padded target positions.”

## 10. Five-minute revision checklist

- Remember your assigned contribution: **dataset selection and preprocessing design**.
- Explain one-hot encoding and the 21-symbol alphabet.
- Memorize Q8-to-Q3 groups: `L/T/S → C`, `H/I/G → H`, `E/B → E`.
- Explain why sequence/label lengths must match.
- Explain dynamic padding, lengths, and masks.
- State clearly that the reported CSV models use 21 features; 42-feature PSSM/CB513 is a separate path.
- Point to `dataset.py` and `collator.py` in the code.
- Do not claim full 3D structure prediction, PSSM-based reported accuracy, or CB513 as the active test set.
