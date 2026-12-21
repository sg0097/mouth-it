# mouth-it

**Silent input for your terminal agent.** Say a sentence silently to your laptop camera; mouth-it reads
your lips, fully offline, and hands its best guesses to your coding agent, which picks the right one
using what it knows about your project.

![How mouth-it works: you silently say a sentence, an on-device lip-reading model produces its top guesses, and your agent picks the one that fits](./docs/how-it-works.svg)

- 🔒 **Private**: video never leaves your machine. No API keys needed.
- 🎯 **Personal**: calibrate the model to *your* face in ~20 minutes.
- 🤖 **Agent-ready**: an [MCP](https://modelcontextprotocol.io) server for Claude Code or any MCP client.

## Why it works

Lip reading is hard: "pat", "bat" and "mat" look identical on the lips. So mouth-it splits the job:
the **lip-reading model** produces its top guesses, and your **agent** chooses between them using
context such as file names, the task at hand, and names in your code.

## Quick start

Requires macOS on Apple Silicon, [`uv`](https://github.com/astral-sh/uv), and a webcam.

```sh
git clone https://github.com/sg0097/mouth-it && cd mouth-it
./setup.sh                      # downloads the models (~1.2 GB)
```

Allow **Camera** access for your terminal app (System Settings → Privacy & Security → Camera).

**Connect it to Claude Code** (or any MCP client):

```sh
claude mcp add mouth-it -- uv run --directory "$(pwd)" --with-requirements requirements.txt --python 3.12 mcp_server.py
```

Then ask your agent: *"read my lips for my next request."* A camera window opens. Press **Space**,
say one sentence silently, then press **Space** again.

## Calibrate to your face (recommended)

The base model learned from TED speakers talking aloud, not from you speaking silently to a laptop.
Calibration closes that gap, entirely on your machine:

```sh
uv run --with-requirements requirements.txt --python 3.12 calibrate.py     # record ~117 short sentences
uv run --with-requirements requirements.txt --python 3.12 personalize.py   # fine-tune and measure
```

`personalize.py` tests on sentences it never trained on and only keeps the new model if it's better.
In our first calibration, word error rate dropped from **119.6% to 80.4%** with just 84 training clips.
More clips help.

## Use it as a typing tool

```sh
uv run --with-requirements requirements.txt --python 3.12 main.py config_filename=./configs/personal.ini detector=mediapipe
```

Press **Space** in the camera window, silently say a sentence (3–6 s), press **Space**, then click where the
text should go. Use `configs/LRS3_V_WER19.1.ini` if you haven't calibrated yet.

## Roadmap

- **Personal word list**: boost your own names and terms during decoding
- **Phrase mode**: near-perfect accuracy for a fixed set of commands
- **GPU decoding**: faster results on Apple Silicon (currently ~10–20 s per clip on CPU)
- **Linux and Windows** support

## Contributing

Issues and pull requests are welcome. Good first areas are the roadmap items above, calibration
sentences, and testing on other machines. Please keep everything offline-first, and never commit face
video, personal models or API keys (the `.gitignore` already covers them).

## Author

Built by [@sg0097](https://github.com/sg0097). If mouth-it is useful to you, a ⭐ helps others find it.

## Licence

MIT (see `LICENSE`). The lip-reading model and pipeline code (`espnet/`, `pipelines/`) come from
[Auto-AVSR](https://github.com/mpc001/auto_avsr) (Imperial College London, Apache 2.0). The model
weights were trained on the [LRS3](https://mmai.io/datasets/lip_reading/) dataset, which has its own
terms. **Check them before any commercial use.**
