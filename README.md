<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/inworld-logo-white.svg">
    <img src="docs/assets/inworld-logo-black.svg" alt="Inworld" width="220">
  </picture>
</p>

<h1 align="center">Voice Isolator</h1>

<p align="center">
  Isolate voices in recordings and live streams at 48 kHz. Apache-2.0.
</p>

<p align="center">
  <a href="https://huggingface.co/inworld/voice-isolator-v1.5"><img src="https://img.shields.io/badge/Hugging%20Face-inworld%2Fvoice--isolator--v1.5-FFD21E?logo=huggingface&logoColor=FFD21E" alt="Hugging Face: inworld/voice-isolator-v1.5"></a>
</p>

---

## TL;DR

The isolator removes background noise and music. Offline, it keeps the room's natural reverb.

| | Offline isolator | Realtime isolator |
|---|---|---|
| Use for | Speech or songs | Live calls and streams |
| Output | Main speaker, all speakers or stereo vocals | Main speaker |
| Context | 8 s speech, 12 s vocals | 0, 20 or 40 ms look-ahead |
| Parameters | 131M (64M for speech) | 58M |
| Checkpoint | [`voice-isolator-v1.5`](https://huggingface.co/inworld/voice-isolator-v1.5) | [`voice-isolator-v1-realtime`](https://huggingface.co/inworld/voice-isolator) |

**Known limits.** Vocals can lose brightness under loud drums or drop out on sustained or processed notes.
Neither model rebuilds what a recording lost, such as missing high frequencies.

## Quick start

```bash
pip install inworld-voice-isolation
curl -LO https://raw.githubusercontent.com/inworld-ai/voice-isolator/main/demo/examples/sample_14.wav
voice-isolate sample_14.wav sample_14_clean.wav
```

By default, `foreground` saves the main speaker to `sample_14_clean.wav` and everything else to `sample_14_clean_background.wav`.
These 48 kHz float32 WAVs sum to the aligned mono input.

| Task | CLI option |
|---|---|
| Keep everyone in an interview | `--policy both` |
| Separate vocals and accompaniment in stereo | `--policy vocals` |

With `--policy vocals`, the model estimates the accompaniment, so the two tracks may not sum exactly to the input.

Use `--output-sr 0` to keep the input rate, `--background noise.wav` to name the background file or `--no-background` for voice only.

```python
from inworld import voice_isolation

wav, rate = voice_isolation.load_audio("sample_14.wav")
isolator = voice_isolation.VoiceIsolator()
voice, background = isolator.separate(wav, rate)
voice_isolation.save_audio("sample_14_clean.wav", voice, rate, subtype="FLOAT")
```

Use `isolator.isolate(wav, rate)` for voice only. Set `isolator.policy = "both"` for conversations or `"vocals"` for songs. Load stereo songs with `mono=False`.

[Interactive demo](https://github.com/inworld-ai/voice-isolator/blob/main/demo/README.md) · [Audio cleanup notebook](https://github.com/inworld-ai/voice-isolator/blob/main/examples/audio_cleanup.ipynb) · [Agent setup](https://github.com/inworld-ai/voice-isolator/blob/main/AGENTS.md#setting-up-the-voice-isolator-for-a-user)

### Check that it runs on your GPU

Run `voice-isolate-doctor` to check the device without downloading weights.
If it reports `cpu` on an NVIDIA machine, install [PyTorch with CUDA](https://pytorch.org/get-started/locally/) in the same environment.
Run `voice-isolate-doctor --full` to download and test the models.

### Streaming

Push 48 kHz mono audio in chunks of any size. Play each result as it arrives, then flush once at the end.
This example uses 20 ms of look-ahead (63 ms algorithmic latency).

```python
import torch
from inworld import voice_isolation

live = voice_isolation.VoiceIsolator(mode="streaming", lookahead_frames=2)
session = live.stream()
wav, rate = voice_isolation.load_audio("sample_14.wav")
chunks = [session.push(chunk) for chunk in wav.split(960)]
chunks.append(session.flush())
voice_isolation.save_audio("sample_14_streamed.wav", torch.cat(chunks), rate)
```

The streaming CLI saves the voice once the file ends.

```bash
voice-isolate sample_14.wav sample_14_streamed.wav --mode streaming --lookahead 2
```

The package downloads and [verifies](https://github.com/inworld-ai/voice-isolator/blob/main/src/inworld/voice_isolation/registry.py) the default weights on first use.
[inworld/voice-isolator-v1.5](https://huggingface.co/inworld/voice-isolator-v1.5) holds the offline model; the realtime model comes from [inworld/voice-isolator](https://huggingface.co/inworld/voice-isolator).
`--model` and `VoiceIsolator()` also accept a checkpoint name, local path or `hf://<org>/<repo>/<file>[@<revision>]`.

## Hardware

Requires Python 3.10+ and PyTorch 2.1+. We tested v1.5 on NVIDIA A100 and CPU.
The isolator selects CUDA, Apple silicon (MPS with PyTorch 2.6+) or CPU, in that order. Override with `--device`.

For long jobs on NVIDIA GPUs, call `optimize_offline` once before processing files.

```python
from inworld import voice_isolation

isolator = voice_isolation.VoiceIsolator()
isolator.optimize_offline(window_batch=8, compile_mode="max-autotune-no-cudagraphs")
wav, rate = voice_isolation.load_audio("sample_14.wav")
voice = isolator.isolate(wav, rate)
```

- **Offline GPU.** With Triton, the isolator's scans run as Triton kernels by default: about 4× faster on an A100 than the plain scan, which `--no-fast-scan` or `fast_scan=False` brings back. `--compile` reaches about 8× after a few minutes of compiling, and `--window-batch 8` adds a little for much more memory.
- **Streaming GPU.** Streams run Triton kernels by default too, with the same switches: a live 20 ms push takes about 12 ms on an A100, not 25 ms. For files, `--optimize` or `live.optimize_streaming()` adds CUDA graphs: about 8× the plain stream.
- **CPU.** Offline isolation of the sample peaks near 3.5 GiB on Linux. On Linux and macOS, `--optimize` uses the system C compiler when available and runs about 1.7× faster on 8–16 threads.

Optimizations can slightly change the output. Keep the default 8 s speech windows and 2 s overlap for consistent results. Avoid float16, which can produce NaNs.
`pip install "inworld-voice-isolation[fast]"` adds optional CUDA Mamba kernels.

If memory is tight during offline speech isolation on CPU, try `--chunk-seconds 4 --overlap-seconds 1`.
Shorter windows can reduce temporary memory use but give the model less context, which may affect quality.
The isolator keeps the full input and output in memory, so longer recordings still need more RAM.

## The VIBE benchmark

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/board-dark.svg">
    <img src="docs/assets/board-light.svg" alt="Inworld VIBE full-band tier: denoising score per system" width="100%">
  </picture>
</p>

VIBE ranks 48 kHz systems on separate denoising and restoration boards. The isolators are on the denoising board, shown here.
Inworld's internal evaluation set is not distributed. [Scoring and board criteria](https://github.com/inworld-ai/voice-isolator/blob/main/bench/README.md)

## Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
    <img src="docs/assets/architecture-light.svg" alt="The isolators' network: STFT, band split, seven dual-path blocks, per-band heads, iSTFT; what the vocals policy adds; the two checkpoints" width="100%">
  </picture>
</p>

The speech network uses the full window offline and limited look-ahead when streaming.
The vocals policy adds a gated stereo branch.

[Architecture details](https://github.com/inworld-ai/voice-isolator/blob/main/MODEL_CARD.md#architecture) · [Training data](https://github.com/inworld-ai/voice-isolator/blob/main/MODEL_CARD.md#training-data)

## Plans

- [x] **v1** — Offline and realtime speech isolation.
- [x] **v1.5** — One offline model with three voice policies.
- [ ] **v2** — One offline and streaming model with optional restoration, evaluated on both VIBE boards.
- [ ] Test smaller GPUs.
- [ ] Expand on-device support beyond Apple silicon.
- [ ] Add natural language prompts.

## Prior releases

**Voice Isolator v1.** Its [offline model](https://huggingface.co/inworld/voice-isolator) (64M) isolates the main speaker and reduces late reverberation.
Select it with `--model voice-isolator-v1` or `VoiceIsolator("voice-isolator-v1")`.

## License

[Apache-2.0](https://github.com/inworld-ai/voice-isolator/blob/main/LICENSE) covers code and weights. See [third-party notices](https://github.com/inworld-ai/voice-isolator/blob/main/NOTICE).

## How to contribute

Pull requests and bug reports are welcome. See [setup and tests](https://github.com/inworld-ai/voice-isolator/blob/main/CONTRIBUTING.md) and [coding conventions](https://github.com/inworld-ai/voice-isolator/blob/main/AGENTS.md).

---

<p align="center">Built for people with ❤️ by Inworld.</p>
