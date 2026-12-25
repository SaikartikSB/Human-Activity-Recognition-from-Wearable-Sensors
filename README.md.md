# Human Activity Recognition from Wearable Sensors (RNN only)

Classifies what a person is doing (walking, climbing stairs, running, sitting, standing or lying) from 6.4-second windows of accelerometer and gyroscope readings, using **recurrent networks only** (GRU/LSTM, no convolutions or attention).

Built for a Kaggle course competition (IIT Madras, Deep Learning & GenAI). **Final test macro-F1: 0.9305.**

## Problem

| | |
|---|---|
| Input | 128 time steps × 6 channels (acc x/y/z, gyro x/y/z), sampled at 20 Hz |
| Output | One of 6 activities |
| Training data | 11,273 labelled windows from 66 people, 5 sensor placements (wrist, pocket, waist, ankle, chest) |
| Test data | 3,749 windows, no subject IDs |
| Metric | Macro-averaged F1 (every class counts equally) |
| Rules | Only `nn.RNN` / `nn.LSTM` / `nn.GRU` (plus Linear, Embedding, dropout, normalisation), trained from scratch. No CNNs, attention, pretrained weights, window-level features (FFT, summary statistics) or training on test data |

The hard part: lying is rare (about 7% of windows), and sitting vs standing look almost identical, especially with a wrist sensor.

## Approach

**Input features.** The 6 raw channels plus 8 values computed at each time step: the magnitude of acceleration and rotation (independent of how the device is oriented) and the first difference of every channel. All 14 channels are standardised.

**Model.**

```
raw window (128 × 6) ──► per-step channels (128 × 14) ──► standardise
                                                     │
sensor placement ──► nn.Embedding(8) ────────────────┤ concatenated at every time step
                                                     ▼
                         Linear → LayerNorm → GELU (hidden size 128)
                                                     ▼
                         2-layer bidirectional GRU or LSTM
                                                     ▼
              [mean pool ‖ max pool ‖ last forward + backward state ‖ placement embedding]
                                                     ▼
                         MLP head → 6 classes
```

**Training.**
- 5-fold `StratifiedGroupKFold`, grouped by **subject**, so validation people are never seen in training
- Class-weighted cross-entropy (square-root inverse frequency) with label smoothing 0.05, to optimise macro-F1
- AdamW, OneCycle learning-rate schedule, gradient clipping, early stopping on validation macro-F1
- Augmentation on the GPU, per batch: random 3-D rotation (up to 30°, same rotation for accelerometer and gyroscope), per-sensor scaling, Gaussian jitter

**Ensemble.** 3 runs (GRU, LSTM, GRU with another seed) × 5 folds = 15 fold models, plus 3 models trained on **all** training subjects. Final prediction = 50% fold ensemble + 50% full-data models.

## Results

Each row changed one thing (or, where noted, two) from the previous best. OOF = out-of-fold macro-F1 on the training set.

| Version | Change | OOF macro-F1 | Test macro-F1 |
|---|---|---|---|
| 1 | Single GRU, 20 epochs | 0.877 | 0.898 |
| 2 | 15-model GRU/LSTM ensemble, 60 epochs | 0.888 | 0.910 |
| 3 | Random (not subject-grouped) folds + 5° rotation | 0.962 (inflated) | 0.893 |
| 4 | Back to subject folds + 3 full-data models | 0.888 | 0.915 |
| 5 | Hidden size 192, 25 models | — | 0.918 |
| **6** | **Version 4 setup, rotation augmentation 15° → 30°** | — | **0.930** |
| 7 | Version 4 setup, rotation 45° | — | 0.917 |

Remaining errors (version 2, out-of-fold) are mostly sitting ↔ standing and lying predicted as sitting.

## What I learned

- **Validation must match the test split.** Random folds put windows from the same person in both training and validation. OOF jumped to 0.962, but the test score *dropped*, because the test set contains new people. Grouping folds by subject gave OOF scores that tracked the leaderboard closely (about 0.02 below).
- **Models trained on every person help.** Each fold model misses 20% of the people. Adding models trained on all 66 subjects improved the test score with unseen people.
- **Augmentation strength has a sweet spot.** Rotation of 30° beat both 15° and 45°: enough to cover how differently people wear a sensor, but not so much that it blurs the tilt difference between sitting and standing.

## How to run

1. Join the competition and create a Kaggle notebook with the competition data attached.
2. Upload `notebook.ipynb` (File → Import Notebook) and set the accelerator to **GPU T4**.
3. Set `FAST_RUN = True` for a quick 5-minute check, or `False` for the full ensemble (about 1 hour).
4. Run all cells. The notebook writes `submission.csv`.

The competition data is not included in this repository.

## Tech stack

Python · PyTorch · NumPy · Pandas · Scikit-learn · Kaggle
