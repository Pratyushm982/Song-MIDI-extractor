# Model card: own_crnn_v2 (our transcription model, improved)

**What it does:** turns piano audio into notes (onset, offset, pitch, velocity). Trained from scratch, no pretrained weights. Select it with `songmidi transcribe <song> --model own_crnn_v2`. The pipeline default stays `hft_finetuned`, which is more accurate.

## Why a second version
An error analysis of [own_crnn](own_crnn.md) on training and validation pieces (no test pieces) showed:
- it underfitted: note F1 0.933 even on pieces it had trained on
- it found 44% of the lowest notes (MIDI 21-35), against 93% in the middle of the keyboard
- half of the missed onsets had a visible peak below the threshold
- validation scores jumped 1-2 points between checks

## Model
- Input: two Constant-Q Transforms of our own (long kernels for pitch detail in the bass, short kernels for sharp attacks), each shifted by 8 harmonic ratios, so a small filter at one key sees that key's harmonics.
- Residual conv stack → 2-layer bidirectional GRU heads for onset, offset and frame (frames conditioned on onsets) plus a velocity head, with a direct per-key path shared by all 88 keys.
- 6.19M parameters.
- Code: `src/songmidi/models/crnn.py` (`HarmonicStack`, `HarmonicCRNN`), config `configs/train/own_crnn_v2.yaml`.

## Training
- Data: the same 40 h MAESTRO v3 training subset (CC BY-NC-SA 4.0) and mix as own_crnn: 40% clean, 30% augmented, 30% other pianos.
- Kaggle T4 x2, 2026-12-20: 36,950 steps in 8.5 h, batch size 32, learning rate 8e-4 decaying over the session.
- Soft onset/offset labels, dropout 0.15, averaged weights (EMA 0.999).
- Best validation note F1 0.942 at step 28,000 (10 MAESTRO + 10 other-piano pieces, first minute). It was flat after about step 26,000.
- Thresholds tuned on validation: onset 0.3 on note F1; frame 0.2 and offset 0.3 on note-with-offset F1.

## Results (`results/own_model.csv`)
Mean over 20 pieces per test set; every model is scored on the same 20.

**MAESTRO test**

| Model | Precision | Recall | Note F1 | + offset | + offset + velocity | Frame F1 |
|---|---|---|---|---|---|---|
| Basic Pitch | 0.746 | 0.641 | 0.681 | 0.232 | 0.112 | 0.638 |
| own_crnn | 0.942 | 0.838 | 0.884 | 0.691 | 0.622 | 0.827 |
| **own_crnn_v2** | 0.960 | 0.926 | **0.943** | 0.806 | 0.763 | 0.884 |
| hft_finetuned | 0.995 | 0.942 | 0.967 | 0.897 | 0.877 | 0.925 |
| hft_pretrained | 0.995 | 0.950 | 0.971 | 0.905 | 0.892 | 0.932 |

**Robust test (other pianos, rooms and noise)**

| Model | Precision | Recall | Note F1 | + offset | + offset + velocity | Frame F1 |
|---|---|---|---|---|---|---|
| own_crnn | 0.914 | 0.787 | 0.842 | 0.470 | 0.363 | 0.608 |
| **own_crnn_v2** | 0.923 | 0.907 | **0.914** | 0.644 | 0.473 | 0.784 |
| hft_pretrained | 0.931 | 0.904 | 0.915 | 0.640 | 0.463 | 0.745 |
| hft_finetuned | 0.977 | 0.905 | 0.939 | 0.794 | 0.591 | 0.861 |

On the robust set it is level with the pretrained hFT-Transformer, which was trained on MAESTRO only and not on augmented audio or other pianos. It beats own_crnn on all 40 pieces.

## Limits
- **Extra notes:** precision (0.960 / 0.923) is below hft_finetuned (0.995 / 0.977).
- **Note lengths on other pianos** are the weakest part (0.644 with offsets).
- **All changes were made at once**, so their separate effects are unknown. Whether bass recall improved as intended was not measured.
- **Small test:** 20 pieces per set, one training run. The lowest piece scores 0.856 on MAESTRO and 0.789 on the robust set.
- **The best frame threshold (0.2) is at the edge of the tested range**, so a lower one might do slightly better.
- **Solo piano only.** Band songs need the separation step first. Not yet tried on a real song.
- **Licence:** trained on CC BY-NC-SA data, so use it non-commercially only.
