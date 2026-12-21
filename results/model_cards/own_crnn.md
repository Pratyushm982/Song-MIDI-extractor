# Model card: own_crnn (our transcription model, trained from scratch)

> Superseded by [own_crnn_v2](own_crnn_v2.md), which scores higher on all 40 test pieces.

**What it does:** turns piano audio into notes (onset, offset, pitch, velocity). Select it with `songmidi transcribe <song> --model own_crnn`. The pipeline default stays `hft_finetuned`, which is more accurate.

## Model
- 16 kHz mono audio → our own Constant-Q Transform (352 bins, 4 per piano key from A0) → conv stack → bidirectional GRU heads for onset and offset → a frame head conditioned on the onsets, plus a velocity head.
- 5.84M parameters, random initialisation, no pretrained weights.
- Code: `src/songmidi/audio/features.py`, `src/songmidi/models/crnn.py`, training `src/songmidi/train/crnn.py`, config `configs/train/own_crnn_full.yaml`.

## Data
- [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro) (CC BY-NC-SA 4.0), official splits: 252 training pieces, 40.0 h.
- Each batch mixes clean MAESTRO (40%), MAESTRO with random room, EQ, noise and codec effects (30%), and the Phase 5 renders on other pianos (30%).

## Training
- Kaggle T4, December 2026: 48,000 steps in 7.1 h, batch size 16, 10 s clips, learning rate 6e-4.
- Validation is the mean note F1 on 6 MAESTRO and 6 other-piano pieces (first minute of each). The best score, 0.825, came at step 32,000; early stopping ended the run 16,000 steps later.
- Decision thresholds were then tuned on the same validation pieces (onset 0.25, frame 0.5), which raised that score to 0.890. The test sets were not used for tuning.

## Results (`results/own_model.csv`)
Mean over 20 pieces per test set; every model is scored on the same 20.

**MAESTRO test**

| Model | Precision | Recall | Note F1 | + offset | + offset + velocity | Frame F1 |
|---|---|---|---|---|---|---|
| Basic Pitch | 0.746 | 0.641 | 0.681 | 0.232 | 0.112 | 0.638 |
| own_crnn_short (Phase 12) | 0.981 | 0.667 | 0.784 | 0.587 | 0.550 | 0.716 |
| **own_crnn** | 0.942 | 0.838 | **0.884** | 0.691 | 0.622 | 0.827 |
| hft_finetuned | 0.995 | 0.942 | 0.967 | 0.897 | 0.877 | 0.925 |
| hft_pretrained | 0.995 | 0.950 | 0.971 | 0.905 | 0.892 | 0.932 |

**Robust test (other pianos, rooms and noise)**

| Model | Precision | Recall | Note F1 | + offset | + offset + velocity | Frame F1 |
|---|---|---|---|---|---|---|
| **own_crnn** | 0.914 | 0.787 | **0.842** | 0.470 | 0.363 | 0.608 |
| hft_pretrained | 0.931 | 0.904 | 0.915 | 0.640 | 0.463 | 0.745 |
| hft_finetuned | 0.977 | 0.905 | 0.939 | 0.794 | 0.591 | 0.861 |

The gain over Phase 12 comes from more data, augmentation, longer training and threshold tuning together. Their separate effects were not measured. Basic Pitch and own_crnn_short were not run on the robust set.

On a real song (Clocks, 4.3 min) it transcribes in 5.9 s with 0.23 GB peak GPU memory. It finds 1,352 notes against 1,842 from hft_finetuned; 95% of its notes match one of those. There is no ground truth for this song, so this is agreement, not accuracy.

## Limits
- **It misses notes.** Recall is the weak side on both test sets (0.838 and 0.787).
- **Note lengths are weak on other pianos:** with offsets required, robust F1 falls to 0.470.
- **Uneven across pieces:** the lowest note F1 is 0.738 on MAESTRO and 0.672 on the robust set; the best is 0.973 on both.
- **Small test:** 20 pieces per set, one training run, so small differences mean little.
- **Solo piano only.** Band songs need the separation step first.
- **Licence:** trained on CC BY-NC-SA data, so use it non-commercially only.
