---
license: apache-2.0
library_name: inworld-voice-isolation
pipeline_tag: audio-to-audio
tags: [audio, speech, speech-enhancement, speech-denoising, noise-suppression, voice-isolation, source-separation, vocals, stereo, 48khz, full-band, streaming, realtime]
---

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
  <a href="https://github.com/inworld-ai/voice-isolator"><img src="https://img.shields.io/badge/GitHub-inworld--ai%2Fvoice--isolator-181717?logo=github" alt="GitHub: inworld-ai/voice-isolator"></a>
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

Inworld VIBE (Voice Isolation Benchmark and Evals) ranks 48 kHz voice isolators on two boards.
The chart is the denoising board, which ranks every system except those that put more than 10 dB more energy above a band-limited input's band than inside it; those are ranked on restoration.
Inworld scores every system on its internal evaluation set, which is not distributed.

[How the systems are scored and what the scores mean](https://github.com/inworld-ai/voice-isolator/blob/main/bench/README.md).

## Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
    <img src="docs/assets/architecture-light.svg" alt="The isolators' network: STFT, band split, seven dual-path blocks, per-band heads, iSTFT; what the vocals policy adds; the two checkpoints" width="100%">
  </picture>
</p>

A band-split dual-path network over the STFT (n_fft 2048, hop 480 at 48 kHz, 10 ms frames).
Each frame's spectrum is cut into 46 bands, narrow at low frequency and wide at the top, one token per band and frame, width 512.
Seven blocks refine the tokens, alternating two kinds.
Four blocks run time attention with rotary position and exclusive self attention, followed by attention across bands.
Three blocks run Mamba along time, followed by Mamba across bands (state 16).
Per-band heads produce a bounded complex mask and a bounded per-bin residual, added to the input spectrum.
Two-sided, this speech network has 64.0M parameters.
The realtime model has 58.2M; its blocks are causal and it carries a look-ahead embedding.
Input is one channel at 48 kHz; nothing is separated or synthesized beforehand.

The offline model, `voice-isolator-v1.5`, has 130.9M parameters and a voice-policy knob.
Its speech policies, `foreground` and `both`, run the speech network, 64.0M parameters, and a learned policy embedding selects between them.
The `vocals` policy adds a gated branch of 66.8M parameters, which the speech policies skip: a residual adapter beside each of the seven blocks, four more blocks of time and band attention entering through learned gates, and two decoders of their own, one for the vocals and one for the accompaniment.
A stereo recording runs as two channels whose band tokens inform each other through a stereo adapter after each block, so swapping the channels of the input swaps them in the output.
The speech policies render 8 s windows overlapping by 2 s, the vocals policy 12 s windows overlapping by 2 s.

## The checkpoints

The offline model, `voice-isolator-v1.5`, is two-sided: every frame sees its whole window, and long inputs render in overlapping windows.
At `foreground` it keeps the main speaker; at `both` it keeps everyone talking; at `vocals` it returns a song's vocals and, beside them, the accompaniment it estimates, in stereo when the input is.
Its speech policies keep the voice in its room, with the room's natural reverberation.
The realtime model, `voice-isolator-v1-realtime`, is causal, with a trained look-ahead of 0, 20 or 40 ms; its algorithmic latency is 63 ms at 20 ms of look-ahead.
At `foreground`, and in the realtime model, the foreground voice is kept: when two people speak at once, the louder voice is kept and one a few dB quieter is removed, while voices at similar levels are usually both kept.
In the speech-enhancement literature, what both models do is denoising (noise suppression): they remove what surrounds the voice and restore nothing the recording lost.
One model that also restores, offline or streaming, is planned for version 2.
On a song's vocals, v1.5 prefers less bleed over bright highs during very loud drums, and it can drop a long sustained or heavily processed note.

## Training data

The speech networks were trained on approximately 10,000 hours of unique audio.
Paired examples built from recorded speech: read and conversational speech in many languages, expressive and character voices, whispered speech, singing, and the speaker's own non-verbal sounds such as laughter, breaths and sighs.
The speech was mixed with environmental and household noise, traffic, rain and wind, music and crowd sound, isolated transient events and competing talkers, through measured and simulated room responses and telephony and codec degradations.
Real recordings of the same speech, captured clean and in rooms, complete the set.
The objective: return the voice as it was recorded, remove everything that is not the speaker (noise, music and other voices; for the realtime model the late room tail too), keep the speaker's own non-verbal sounds, level and timing, and invent nothing.

The offline model's speech network was trained on a subset of these datasets, continuing from the offline model of the prior release, with a target that keeps the voice's room.
Its vocals branch was then trained with the speech network frozen, on stereo music: real multitrack recordings, instrumental backing tracks of songs, singing corpora and instrumental pools, mixed as stereo songs at 48 kHz.

Third-party datasets used in training are credited in [NOTICE](NOTICE).

## Prior releases

- **Voice Isolator v1** ([inworld/voice-isolator](https://huggingface.co/inworld/voice-isolator)), the first release: denoising only, with one offline and one realtime model.
  Its offline model, `voice-isolator-v1` (64.0M parameters, 8 s chunks overlapping by 2 s), keeps the main speaker and removes the late room tail; v1.5 replaces it.
  It still loads by name, `VoiceIsolator("voice-isolator-v1")` or `--model voice-isolator-v1`, and the benchmark shows it beside v1.5.
  It was also tested on Hopper and Blackwell GPUs (H100, B200 and B300).
  Its realtime model, `voice-isolator-v1-realtime`, is the realtime model of v1.5 too.

## License

Code and weights are Apache-2.0 ([LICENSE](LICENSE)).
Third-party notices are in [NOTICE](NOTICE).

## How to contribute

Everyone is welcome to use the model however they like and to make it better in any way they see fit!
Development happens on GitHub: see [CONTRIBUTING.md](https://github.com/inworld-ai/voice-isolator/blob/main/CONTRIBUTING.md) for setup, tests and bug reports.

---

<p align="center">Built for people with ❤️ by Inworld.</p>
