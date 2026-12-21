# Chaplin — personal lip reading for terminal agents

![Chaplin Thumbnail](./thumbnail.png)

Mouth a sentence at your laptop camera and Chaplin reads your lips — fully offline. It can type what
you mouthed, or hand its best guesses to a coding agent in your terminal (Claude Code or any
[MCP](https://modelcontextprotocol.io) client), which picks the right one using what it knows about
your project and conversation.

Lip reading alone is hard: many words look the same on the lips. Chaplin splits the work:

- **The lip-reading model does the reading** — and you can **calibrate it to your own face** in about
  20 minutes, on your own machine.
- **The agent only does the last step** — choosing among the model's top guesses using context
  (file names, what you just asked, names in your project).

## Requirements

- macOS on Apple Silicon (tested on an M1 Pro, 16 GB). Other platforms may work but are untested.
- [`uv`](https://github.com/astral-sh/uv)
- A webcam. Optional: an earphone/earbud microphone for the audio mode.

## Setup

```sh
git clone https://github.com/sg0097/chaplin
cd chaplin
./setup.sh          # downloads the lip-reading model and language model (~1.2 GB)
```

Grant **Camera** access to the app you run Chaplin from (Terminal, iTerm, VS Code…) in
System Settings → Privacy & Security → Camera.

## 1. Calibrate to your face (recommended)

The base model was trained on TED-talk speakers talking aloud. Reading *your* lips, mouthing silently
at a laptop, is a different job. Calibration fixes much of that:

```sh
uv run --with-requirements requirements.txt --python 3.12 calibrate.py     # record ~117 sentences
uv run --with-requirements requirements.txt --python 3.12 personalize.py   # fine-tune + measure
```

`calibrate.py` shows one sentence at a time: **Space** to start, mouth it the way you will really use
Chaplin, **Space** to stop. You can quit (`q`) and resume any time.

`personalize.py` holds out every 6th clip as a test set, measures word error rate (WER) with the
original model, fine-tunes the visual front end and lower encoder layers on your Mac's GPU, and
measures again. **It only saves the personal model if the error rate drops.** Everything stays local
in git-ignored folders (`calibration_data/`, `benchmarks/LRS3/models/personal/`).

Example from one calibration (19 held-out sentences):

| | Word error rate |
|---|---|
| Base model | 119.6% |
| After calibration (84 training clips, ~20 min training) | 80.4% |

More clips help: 84 is very little. Results vary by person, lighting and camera.

## 2. Use it with a terminal agent (MCP)

Register the MCP server (Claude Code shown; any MCP client works):

```sh
claude mcp add chaplin -- uv run --directory "$(pwd)" --with-requirements requirements.txt --python 3.12 mcp_server.py
```

Then just ask the agent to take your input by lip reading ("read my lips for the next request").
Tools:

| Tool | What it does |
|---|---|
| `read_lips(max_seconds=8)` | Opens a camera window. Space, mouth one sentence, Space. Returns the top 5 guesses with relative confidence. |
| `last_lip_reading()` | Guesses for the latest clip recorded in the Chaplin app window. |

The server returns guesses, not a single answer, plus guidance telling the agent to choose by context
and to ask you when nothing fits. Decoding takes ~10–20 s per clip on a laptop CPU.

## 3. Use it as a typing tool

```sh
uv run --with-requirements requirements.txt --python 3.12 main.py \
    config_filename=./configs/personal.ini detector=mediapipe      # or configs/LRS3_V_WER19.1.ini
```

Click the camera window, press **Space**, mouth one sentence (3–6 s works best), press **Space**, and
click where the text should go. The best guess is typed at your cursor; the alternatives are printed in
the terminal. `q` quits. (The Option/Alt key also toggles recording if your terminal has
Accessibility/Input Monitoring permission.)

Options (append `key=value`):

| Option | Values | Default |
|---|---|---|
| `mode` | `lips`, `audio` (earphone mic + Whisper), `both` | `both` |
| `mic` | `auto` (wired earphones, then earbuds; never the laptop mic) or part of a device name | `auto` |
| `corrector` | `none` (local formatting only), `claude` (needs `ANTHROPIC_API_KEY`), `ollama` | `none` |

Nothing leaves your machine unless you choose `corrector=claude`.

## Privacy

- Video, audio and models stay on your machine. Calibration clips and personal models are git-ignored.
- The MCP server deletes each recorded clip right after decoding.
- The latest guesses are cached locally at `~/Library/Caches/chaplin/last_reading.json` for
  `last_lip_reading`.

## Technical notes

- **Frame rate fix:** the model expects 25 fps; clips were recorded at 16 fps and fed unconverted, so the
  model saw lip motion ~1.5× too fast. Clips are now timestamped and resampled to exactly 25 fps.
- Full-resolution, lightly compressed frames instead of 1/3-size, JPEG-quality-25 frames.
- Personal calibration (`calibrate.py`, `personalize.py`) and top-N candidates (`AVSR.infer_nbest`).
- MCP server (`mcp_server.py`, `record_clip.py`).
- Optional microphone mode with on-device Whisper (MLX) and external-mic selection.
- Compatibility: replaced `torchvision.io.read_video` (removed in recent torchvision); pinned
  `mediapipe<0.10.30` (the `solutions` API was removed).
- Space key toggles recording in the camera window (no OS permissions needed); a failed clip no longer
  crashes the app.

## Licence

MIT — see `LICENSE`. Third-party components keep their own licences:

- Lip-reading model, language model and pipeline code (`espnet/`, `pipelines/`) come from
  [Auto-AVSR](https://github.com/mpc001/auto_avsr) and
  [Visual Speech Recognition for Multiple Languages](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages)
  (Imperial College London), Apache 2.0. The SentencePiece tokenizer
  (`pipelines/tokens/unigram5000.model`) is from Auto-AVSR.
- The model weights were trained on the [LRS3](https://mmai.io/datasets/lip_reading/) dataset, which has
  its own terms of use. **Check those terms before any commercial use.** Weights are downloaded by
  `setup.sh` from their published location, not redistributed in this repository.
