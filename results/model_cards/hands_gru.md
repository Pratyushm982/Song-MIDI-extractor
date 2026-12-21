# Model card: hands_gru (learned left/right hand split)

**What it does:** given the transcribed notes of a piano piece (onset, offset, pitch, velocity), it decides for every note whether the right or the left hand plays it. The pipeline uses it to build the "Right Hand" and "Left Hand" MIDI tracks that colour the player's falling bars.

## Model
- Bidirectional GRU: a 32-dimensional pitch embedding plus 8 note features (pitch, time since the previous and until the next onset, duration, velocity, chord size, rank in the chord, distance from the chord's mean pitch) → linear layer → 2 × 128 bidirectional GRU → P(right hand) per note.
- About 0.5M parameters. It reads the whole piece at once and runs on the CPU in under a second for a 4-minute song.
- Code: `src/songmidi/models/hands.py`, training `src/songmidi/train/hands.py`, config `configs/train/hands_gru.yaml`.

## Data
- [ASAP](https://github.com/CPJKU/asap-dataset) (CC BY-NC-SA 4.0): MAESTRO performances aligned note by note to MusicXML scores. Only the robustly aligned performances are used.
- Label = the staff of the aligned score note: staff 1 (treble) = right hand, other staves = left. Played notes that have no score note (insertions) are kept as context but not scored.
- The split is by piece (a hash of composer and title), so no piece appears in two splits.
  - Test: 41 performances, 68,875 labelled notes.
  - Validation: 38 performances, 92,399 notes.

## Training
- Run on Kaggle (T4), 2026-12-16.
- 256-note windows with batch size 32, AdamW (lr 2e-3, warm-up then cosine decay), masked binary cross-entropy.
- Augmentation: pitch shift ±4 semitones, tempo 0.8–1.25×, note lengths 0.5–2× (transcribed offsets differ from played ones), velocity noise.
- The best validation accuracy came at step 1000. Training stopped early at step 4000.

## Results (`results/hands.csv`, note accuracy)

| Split | Middle-C split | Phase 4 rules | **hands_gru** |
|---|---|---|---|
| Validation | 0.840 | 0.837 | **0.922** |
| Test | 0.913 | 0.869 | **0.922** |

On a real song (Clocks, transcribed by hft_finetuned), the same key switching hands between presses dropped from 172 times (rules) to 33.

## Limits
- **Staff is not hand.** Pianists sometimes play treble-staff notes with the left hand and the reverse (crossings), so the labels are a close stand-in, not true fingering. No true-hand test set was used: PIG needs a registration form.
- **Mostly classical training data.** Pop or band arrangements and transcription errors (ghost notes, merged notes) differ from the clean performances it learned from.
- **It overfits.** Training loss fell to about 0.04 while validation accuracy levelled off around 92% after step 1000. More data or more regularisation is the next lever.
- **Licence:** trained on CC BY-NC-SA data, so use it non-commercially only.
