# Model card: hft_finetuned

Sony's hFT-Transformer (MAESTRO-pretrained, 5.52M params), fine-tuned with this project's own training loop so it holds up on pianos and rooms it never heard.

## Training
- **Start:** `checkpoints/hft_pretrained/hft_maestro.pt` (Sony, CC BY-NC-SA 4.0).
- **Data:** the Phase 5 robust set (MAESTRO MIDI rendered through 4 free SoundFonts: upright_kw, ydp_grand, fm_piano1, fm_piano2, plus random room echo, EQ, noise, gain and MP3), 5.2 h, mixed with 30% clean MAESTRO audio.
- **Targets:** Sony's soft onset/offset labels, frame labels and 128-class velocity; BCE + CE on both decoder outputs.
- **Stage A:** frequency-axis blocks frozen, 1.65M params train; 3,000 steps, batch 4, lr 1e-4.
- **Stage B:** all params train from stage A's best; 8,000 steps, batch 4, lr 2e-5, warm-up then cosine decay. Best checkpoint at step 7,000.
- **Hardware:** Kaggle T4 (one GPU), fp16 mixed precision, 7.8 GB peak; 3.8 h of training.
- **Selection:** mean note F1 on 6 robust + 6 MAESTRO validation pieces, checked every 500/1,000 steps.

## Results (20 test pieces each, onset tolerance 50 ms)

| Test set | Model | Note F1 | + offsets | + velocity | Frame F1 |
|---|---|---|---|---|---|
| Robust (unseen pianos: Salamander, Old Piano FB) | pretrained | 0.915 | 0.640 | 0.463 | 0.745 |
| | stage A | 0.927 | 0.748 | 0.515 | 0.829 |
| | **fine-tuned** | **0.939** | **0.794** | **0.591** | **0.861** |
| MAESTRO (clean) | pretrained | 0.971 | 0.905 | 0.892 | 0.932 |
| | stage A | 0.969 | 0.900 | 0.883 | 0.928 |
| | **fine-tuned** | **0.967** | **0.897** | **0.877** | **0.925** |

Per piano on the robust test (note F1): Salamander 0.939 → 0.950, Old Piano FB 0.891 → 0.928.

The largest gain is in note ends (offset F1 +15 points) and loudness (+13 points). Clean MAESTRO drops 0.4 points, inside the 1-point limit.

## Limits
- The robust test is synthesised (SoundFonts + simulated rooms), not real recordings of other pianos.
- Ghost-note filter tuning on 10 MAESTRO validation pieces found no setting that helps either model; the pipeline keeps the cheap 0.05 s / velocity 20 filter.
- Weights inherit the non-commercial licence of the pretrained checkpoint and MAESTRO (CC BY-NC-SA 4.0). Not for commercial use.

Files: `checkpoints/hft_finetuned/best.pt` (git-ignored), `results/finetune.csv`, logs in `runs/hft_finetuned/`, raw Kaggle output in `results/kaggle_phase6/`.
