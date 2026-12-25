# Gameplay Highlights

Finds the best moments in long gameplay recordings and cuts them into short clips. Everything runs on your own computer and the original videos are never modified.

![Voting page with an invented demo video](docs/votacion.png)

**This repository has no real recordings, transcripts or votes.** The demo creates an invented video.

## About this project

I wanted to find the funny parts of my recordings without watching them in full. I defined the problem and voted on the clips to check whether the results were good. The code was written with AI tools.

It already helps me find good clips, but it is still a work in progress and the selection needs polishing.

This is a public version of the scripts I run on my PC. The code, comments and voting page are in Spanish.

## How it works

There are two ways to find moments:

| Method | What it looks for | Needs |
| --- | --- | --- |
| Volume (`volumen.py`) | Seconds where the sound jumps above its normal level | ffmpeg |
| AI (`analizar.py`, `calificar.py`, `elegir.py`) | Laughs, shouts and what people say | ffmpeg and an NVIDIA GPU |

The AI method has three steps:

1. `analizar.py` detects laughs and shouts with an audio model (AST) and transcribes the voices with Whisper large-v3-turbo.
2. `calificar.py` asks a local language model (Qwen 2.5 3B) to rate every 30 seconds of conversation from 0 to 9.
3. `elegir.py` cuts the best-rated parts and builds a page to watch and vote on the clips.

Then `evaluar.py` compares each signal against my votes with AUC, to see which one separates good clips from bad ones.

## Decisions worth knowing

- **Normal level ignores silence.** A microphone is quiet most of the time. Compared with silence, any word would look like a moment.
- **Whisper only gets parts with voice.** On silence it tends to invent text, so those parts are skipped and common invented phrases are removed.
- **The rating uses probabilities.** Instead of the single digit the model answers, it takes the average weighted by how likely each digit is. That gives finer ratings.
- **Video is copied, not re-encoded.** Cutting is fast and keeps the quality.

## Run the demo

You need Python 3.12 or newer and [ffmpeg](https://ffmpeg.org/) in your PATH. No GPU needed.

```bash
pip install -r requirements.txt
python demo.py
```

It creates an 8-minute video with four loud moments and runs the project on it. Open `salida/demo/clips/index.html` to see the result. In the demo, the transcript, ratings and votes are invented, so its AUC values say nothing about real accuracy.

## Use it with your videos

```bash
# By volume
python volumen.py "my video.mkv"

# With AI
pip install -r requirements-ia.txt
python analizar.py "my video.mkv" --voces 2,3
python calificar.py
python elegir.py
```

- `--voces 2,3` picks the audio tracks with voices, for example Discord and microphone.
- `--omitir 2` leaves a track out of the mix when another one already includes it.
- The models are downloaded from Hugging Face the first time.
- If ffmpeg is not in your PATH, set `FFMPEG` and `FFPROBE` to the full paths.

To measure the signals, vote on the volume clips, click "Guardar votos", move `votos.json` to this folder and run `python evaluar.py`.

## Tests

```bash
python -m unittest discover tests
```
