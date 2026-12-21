<h1 align="center">Song MIDI</h1>

<h4 align="center">Turn a song into a piano MIDI file with neural networks, then learn it in a falling-notes player.</h4>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11-blue.svg" alt="Python 3.11">
  <img src="https://img.shields.io/badge/PyTorch-2.11-ee4c2c.svg" alt="PyTorch 2.11">
  <img src="https://img.shields.io/badge/player-TypeScript-3178c6.svg" alt="Player: TypeScript">
  <a href="LICENSE"><img src="https://img.shields.io/badge/code%20license-MIT-green.svg" alt="Code license: MIT"></a>
</p>

<p align="center">
  <a href="#summary">Summary</a> •
  <a href="#key-features">Key Features</a> •
  <a href="#how-to-use">How To Use</a> •
  <a href="#results">Results</a> •
  <a href="#how-it-works">How It Works</a> •
  <a href="#project-structure">Project Structure</a> •
  <a href="#model-cards">Model Cards</a> •
  <a href="#credits">Credits</a> •
  <a href="#license">License</a>
</p>

<p align="center">
  <img src="docs/images/player.png" alt="The falling-notes player showing Coldplay's Clocks, with left-hand notes in orange and right-hand notes in blue" width="800">
</p>

<p align="center">
  <img src="results/figures/note_f1.png" alt="Note F1 of every transcription model on two test sets" width="640">
</p>

## Summary

Song MIDI listens to a song, works out the piano notes and saves them as a two-hand MIDI file. A web player then shows the notes falling onto a keyboard, so you can slow the song down, loop a hard part and practise one hand at a time. It runs on your own computer.

Three of its models were trained for this project: a fine-tuned transcription transformer, a transcription network trained from scratch, and a network that decides which hand plays each note. On solo piano the transcription is close to the recording. On a full band song, expect a playable piano arrangement rather than an exact copy.

## Key Features

* **Song in, MIDI out:** separates the piano from the mix, transcribes it, finds the beats and bars, and splits the notes into left and right hand.
* **Choice of transcription models:** the fine-tuned transformer, the from-scratch network or Basic Pitch, all scored on the same benchmark.
* **Falling-notes player:** bars show note length, colours show the hand, and each key lights up as its note lands.
* **Slow practice:** speed from 0.25x to 1x without changing the pitch, and an A–B loop by bars.
* **One hand at a time:** switch off either hand and play it yourself.
* **Wait mode:** the song stops until you press the right key, on the computer keyboard or a MIDI keyboard (Chrome or Edge).
* **Original audio in sync:** play along with the real recording instead of the piano sound.

## How To Use

You'll need [Git](https://git-scm.com), [uv](https://docs.astral.sh/uv/), [Node.js](https://nodejs.org) LTS and [ffmpeg](https://ffmpeg.org). An NVIDIA GPU is recommended. The project was built and tested on Windows.

```powershell
# Clone this repository
git clone https://github.com/Pratyushm982/Song-MIDI-extractor.git
cd Song-MIDI-extractor

# Install the Python and player dependencies
uv sync
npm --prefix player install

# Download the trained models and piano sounds, then build the player
uv run python scripts/fetch_models.py
uv run python scripts/fetch_samples.py
npm --prefix player run build

# Check the setup, then start the app (opens http://127.0.0.1:8000)
uv run songmidi doctor
uv run songmidi serve
```

`fetch_models.py` downloads the trained models (93 MB) from the [releases page](https://github.com/Pratyushm982/Song-MIDI-extractor/releases). The first song also downloads the separation and beat models (about 800 MB). To switch models in the app, use Songs → Advanced → Model:

| Model | What it is |
|---|---|
| `hft_finetuned` (default) | The fine-tuned transformer, the best on unfamiliar pianos |
| `hft_pretrained` | The transformer before fine-tuning |
| `own_crnn_v2` | The network trained from scratch |
| `basic_pitch` | Spotify's ready-made model, used as a baseline |

To train them again, use the notebooks in `kaggle/`.

You can also transcribe from the command line. The MIDI file is saved in `data/library/<song>/`:

```powershell
uv run songmidi transcribe "my-song.mp3"
```

## Results

Note F1 on 20 test pieces per set. A note counts when its pitch is right and it starts within 50 ms.

<!-- results:start -->
| Model | MAESTRO note F1 | Other pianos note F1 |
|---|---|---|
| hFT-Transformer (pretrained) | 0.971 | 0.915 |
| hFT-Transformer, fine-tuned | 0.967 | 0.939 |
| Own CRNN v2, from scratch | 0.943 | 0.914 |
| Basic Pitch | 0.681 | – |
<!-- results:end -->

* **Fine-tuning** raised note F1 on pianos the model had never heard, and improved note lengths much more. It cost 0.004 on MAESTRO.
* **The from-scratch network** has 6.2M parameters and was trained on 40 hours of piano in one 8.5-hour Kaggle session.
* **The hand split** gives 92.2% of notes to the correct hand, against 91.3% for a simple split at middle C.

The [full report](results/report.md) has every metric, the speed measurements and what was not measured. Rebuild it with `uv run songmidi report`.

## How It Works

```
song ─▶ piano separation ─▶ transcription ─▶ clean-up ─▶ beats and bars ─▶ hand split ─▶ MIDI ─▶ player
        (BS-RoFormer)       (choice of model)              (beat_this)      (GRU)
```

The from-scratch network reads two Constant-Q Transforms of the audio, whose frequency bins line up with piano keys. One is tuned for pitch and the other for sharp note starts. Each is shifted by the harmonic series, so a small filter at one key sees that key's overtones. Convolutions and recurrent layers then predict where each note starts, ends and how loud it is.

## Project Structure

```
Song-MIDI-extractor/
├── src/songmidi/
│   ├── audio/         # loading audio, Constant-Q Transform
│   ├── data/          # dataset download, labels, augmentation
│   ├── models/        # own networks and the hFT-Transformer port
│   ├── inference/     # one common interface for every transcription model
│   ├── train/         # training loop and one setup per model
│   ├── pipeline/      # song to MIDI: separation, notes, beats, hands, export
│   ├── eval/          # metrics, benchmark, report
│   ├── server/        # local web API and song library
│   └── cli.py         # the songmidi command
├── player/            # falling-notes player (TypeScript, Canvas, Tone.js)
├── configs/           # dataset, training and benchmark settings
├── kaggle/            # training notebooks for free Kaggle GPUs
├── docs/images/       # screenshot
├── results/           # scores, report, figures, model cards
└── scripts/           # model, sample and SoundFont downloads, ghost-note tuning
```

## Model Cards

* **[hft_finetuned](results/model_cards/hft_finetuned.md):** the default model, fine-tuned for pianos and rooms outside MAESTRO
* **[own_crnn_v2](results/model_cards/own_crnn_v2.md):** the from-scratch network, and the error analysis behind it
* **[hands_gru](results/model_cards/hands_gru.md):** the left/right hand split

## Credits

- [hFT-Transformer](https://github.com/sony/hFT-Transformer) (Sony, MIT code, CC BY-NC-SA 4.0 weights): ported model code and the starting point for fine-tuning
- [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro) (Google Magenta, CC BY-NC-SA 4.0): piano recordings with aligned MIDI, used for training and testing
- [ASAP](https://github.com/CPJKU/asap-dataset) (CC BY-NC-SA 4.0): scores aligned to performances, used for the hand labels
- [Onsets and Frames](https://arxiv.org/abs/1710.11153) (Google Magenta): the idea of predicting sustained notes from detected note starts
- [Basic Pitch](https://github.com/spotify/basic-pitch) (Spotify): the baseline model
- [BS-RoFormer inference](https://github.com/openmirlab/bs-roformer-infer) and [beat_this](https://github.com/CPJKU/beat_this): pretrained piano separation and beat tracking
- Salamander Grand Piano by Alexander Holm (CC BY 3.0): the player's piano sound, and a test piano
- [FreePats](https://freepats.zenvoid.org) pianos: YDP Grand Piano by Zenph/OLPC (CC BY 3.0), plus Upright Piano KW, FM Piano 1 and 2, and Old Piano FB (CC0), used to render training and test audio

## License

The code is released under the MIT License, see [LICENSE](LICENSE). The ported hFT-Transformer code keeps [Sony's MIT License](src/songmidi/models/hft/LICENSE).

Model weights trained with this code are for **non-commercial use only**, because MAESTRO, ASAP and the pretrained hFT-Transformer weights are CC BY-NC-SA 4.0.
