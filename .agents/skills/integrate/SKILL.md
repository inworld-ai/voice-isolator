---
name: integrate
description: Integrate the Inworld Voice Isolator (the inworld-voice-isolation package) into another Python project or service via the pip package - install with the right extras, load weights by registry name, Hugging Face path or local file, call isolate() or the CLI correctly (rates, shapes, chunking, device, memory), and pin versions. Use when someone wants to use the model rather than develop it.
---

# Integrate the Inworld Voice Isolator

## Install

```bash
pip install inworld-voice-isolation                    # the library (plain PyTorch path)
pip install "inworld-voice-isolation[fast]"            # + the Mamba CUDA kernels (needs a CUDA toolchain to build)
```

- Python ≥ 3.10, PyTorch ≥ 2.1 (install torch for your CUDA first if you need a specific build).
- The `fast` extra provides optional CUDA Mamba kernels. Without it the scan runs in
  plain PyTorch on CUDA and the CPU; on Apple's GPU (`mps`) it runs as a built-in
  Metal kernel. Streaming uses plain PyTorch along time and the optional kernels
  across frequency. Measure throughput on the target hardware and audio.
- Weights come from the Hub on first use, fp32 safetensors: `inworld/voice-isolator-v1.5`
  (`denoiser.safetensors` 524 MB, the offline model) and `inworld/voice-isolator`
  (`denoiser_realtime.safetensors` 233 MB, the realtime model; and version 1's offline
  `denoiser.safetensors`, 256 MB). They land in the standard HF cache (`HF_HOME` / `HF_HUB_CACHE`).
  For an air-gapped machine: run `voice-isolate-doctor --full` on a connected one, copy that
  cache over and set `HF_HUB_OFFLINE=1`. A plain `hf download` fetches a repository's newest
  commit, not the one the package pins, and the offline load then fails.
- Importing the package never imports mamba_ssm, demucs, transformers or gradio and never
  touches the network; the first `VoiceIsolator(...)` does.
- When PyPI cannot install it, the install routes, in order, are in
  [the setup section of AGENTS.md](../../../AGENTS.md#setting-up-the-voice-isolator-for-a-user).
- After installing, run `voice-isolate-doctor --full`: it fetches both models, runs each on
  the device inference would use and ends with `All set: …` or one line per problem.

## Load

```python
from inworld import voice_isolation

isolator = voice_isolation.VoiceIsolator("inworld/voice-isolator-v1.5")   # the release: file + sha256 check
isolator = voice_isolation.VoiceIsolator("voice-isolator-v1.5", policy="both")  # a registry name picks a checkpoint directly
isolator = voice_isolation.VoiceIsolator("voice-isolator-v1")                    # version 1, still loadable
isolator = voice_isolation.VoiceIsolator("hf://inworld/voice-isolator-v1.5/denoiser.safetensors@main")
isolator = voice_isolation.VoiceIsolator("/models/denoiser.safetensors", device="cuda:1")
live = voice_isolation.VoiceIsolator("inworld/voice-isolator-v1.5", mode="streaming", lookahead_frames=2)
# VoiceIsolator.load(...) is the same call with the same arguments
```

- `inworld/voice-isolator-v1.5` loads the checkpoint for the mode: `voice-isolator-v1.5` offline,
  `voice-isolator-v1-realtime` for streaming. It is the default, so `VoiceIsolator()` and
  `VoiceIsolator(mode="streaming")` work too. `inworld/voice-isolator` names version 1:
  `voice-isolator-v1` offline.
- `voice-isolator-v1.5` has a voice-policy knob: `policy` (constructor argument, attribute,
  `--policy` on the CLI) is `"foreground"` (the default: the main speaker), `"both"` (everyone
  talking) or `"vocals"` (a song's vocals). At `"vocals"` a two-channel input stays stereo, in the
  layout it came in, and `separate()` returns `(vocals, accompaniment)`; `load_audio(path, mono=False)`
  keeps a file's channels. `policies` lists the knob's positions; a checkpoint without the knob
  (`voice-isolator-v1`) has none and refuses a policy.
- `voice_isolation.MODELS` lists the registry (repo, filename, sha256, revision, stage, description).
- `hf://<org>/<repo>/<file>[@<revision>]` fetches any Hub file with no checksum; pin a
  revision (tag or commit) in production instead of `main`.
- `device` defaults to CUDA when available, else `mps` on an Apple-silicon Mac with PyTorch ≥ 2.6
  (earlier versions keep the CPU), else the CPU. Keep one `VoiceIsolator`
  per process/GPU and reuse it. It is not thread-safe across concurrent calls; serialise calls or
  run one worker per GPU.
- `mode` is `"offline"` (every frame sees its whole chunk, best quality, the default; for `voice-isolator-v1.5`) or
  `"streaming"` (causal, for `voice-isolator-v1-realtime`; `lookahead_frames` is one of
  `live.lookahead_choices`, frames of 10 ms). Each released checkpoint runs in one mode; only a
  dual-mode checkpoint switches with `.mode = ...`.

## Call

```python
clean = isolator.isolate(wav, sample_rate)                          # same type and rate back
clean48 = isolator.isolate(wav, sample_rate, output_sample_rate=48000)

session = live.stream(block_frames=4)                         # delay in samples: session.latency_samples
out = session.push(piece)                                     # the samples that became final (same type as the piece)
tail = session.flush()                                        # the rest, once the input ends
```

- `wav`: 1-D mono or 2-D stereo (`[C, T]` or `[T, C]`, downmixed to mono), NumPy array or
  torch Tensor, float in [-1, 1] or integer PCM. Output is mono, same container type, length
  matched to the input, at the input rate unless `output_sample_rate` is given. Resampling in
  and out is kaiser-quality (`voice_isolation.resample`).
- Any input rate works. Content above the input's bandwidth is never invented: a 16 kHz input
  comes back band-limited to 8 kHz even at `output_sample_rate=48000`.
- `offline_passes` (constructor argument, `--offline-passes` on the CLI) runs the offline model again over
  its own output, in the same chunks and precision: None takes the checkpoint's own count (one for the
  released files). Each pass costs one offline render, so two passes double the time; above one it applies
  to offline mode only.
- Offline, long audio is processed in the checkpoint's chunks, 8 s with a 2 s crossfade for the speech policies and
  `voice-isolator-v1`, 12 s with a 2 s crossfade for the vocals policy (`chunk_seconds`,
  `overlap_seconds` override); halve `chunk_seconds` if GPU memory is tight. On a CPU one window renders at
  a time, so memory follows the window, not the file: in float32 on Linux the bundled 10.77 s sample peaks
  near 3.5 GiB (3.9 GiB at the vocals policy), and near 2.8 GiB with `chunk_seconds=4, overlap_seconds=1`,
  which changes the output. In streaming mode
  `isolate()` runs the stream itself over the clip (no chunks, no seams, exactly what a live
  session gives); `isolate_many()` streams up to 16 clips in
  lockstep for throughput.
- The input's level is left alone: output level matches input level, with no normalisation.
  Isolated speech can peak above full scale; when writing integer PCM, scale such a file down
  rather than clipping it (`voice_isolation.save_audio` does).
- The streaming session wants 48 kHz mono float samples; resample before pushing. Pieces of any
  size work and never change the output; `block_frames` controls work per call, without
  adding algorithmic latency. See `MODEL_CARD.md` for the algorithmic latency.
  The state is never reset within a session.
- On an NVIDIA GPU with Triton a session runs Triton kernels by default: a 20 ms push takes about
  12 ms on an A100, where the plain code takes 25 ms. The isolator's first session loads them, a few
  seconds where the machine has yet to compile them: open one before a live call needs it.

## Batch / CLI

```bash
voice-isolate noisy.wav clean.wav                          # clean.wav and clean_background.wav, both float32
voice-isolate in_dir/ out_dir/ --shard 0 --num-shards 4       # resumable, one worker per shard/GPU
voice-isolate in.wav out.wav --model hf://inworld/voice-isolator-v1.5/denoiser.safetensors
voice-isolate in.wav out.wav --output-sr 0                  # keep the input rate for both float WAVs
voice-isolate in.wav out.wav --background noise.wav          # explicit background path, one input file
voice-isolate in.wav out.wav --no-background --float32        # voice only, float WAV
voice-isolate in.wav out.wav --mode streaming --lookahead 2   # what a live stream with 20 ms look-ahead gives
voice-isolate in_dir/ out_dir/ --optimize                     # CPU: the scans as compiled C (an NVIDIA GPU runs its Triton scans by default)
voice-isolate in_dir/ out_dir/ --no-fast-scan                 # NVIDIA GPU: the default scan instead of the Triton kernels
voice-isolate in_dir/ out_dir/ --compile                      # long jobs: also torch.compile the network
```

Offline writes the requested voice WAV and `<output-stem>_background.wav`. Both use
float32 at the output rate, without independent normalization; their sum reconstructs
the aligned mono input. `--background` overrides the companion path for one input
file. `--no-background` disables it and uses PCM16 unless `--float32` is supplied.
Streaming writes only the voice.

Directory mode mirrors the tree and resumes only when all requested outputs for a
recording exist. The output directory must be outside the input tree. Collisions
with another output or any input are refused before inference. A failed file prints
`FAIL <file>` and the batch continues with a nonzero exit status.
`CUDA_VISIBLE_DEVICES` selects the GPU per worker.

## Pinning and updates

- Pin the package (`inworld-voice-isolation==<version>`) and refer to the model by the repository id
  or a registry name: the name → file → sha256 mapping is part of the package, so a package version always
  resolves the same weights. Use `hf://...@<revision>` only when you deliberately want a file
  the registry does not know.
- The package version tracks the API, the registry name tracks the model (`voice-isolator-v1.5` for
  recorded audio, offline, with its three policies; `voice-isolator-v1-realtime` for live audio, streaming
  only; `voice-isolator-v1`, version 1's offline model). Read the model card (`README.md` on the Hub
  repo, `MODEL_CARD.md` in this repository) for what the weights were trained and evaluated on.
- Licenses: code and weights Apache-2.0; the Mamba kernels Apache-2.0.

## Throughput

`isolator.isolate_many([clip, ...], sample_rate)` isolates a list of clips, grouping equal
lengths into one separator pass; results equal `isolate()` to about 1e-5 and come back in input
order. On a GPU the separator is compute-bound, so for bulk work spread clips over several
cards, one process per card: several processes sharing one card are slower than one. On an
NVIDIA card with Triton, offline rendering runs the Mamba scans as one Triton kernel each by
default, about four times faster on an A100 than the default scan (twice in float32), whatever the
clips' lengths. Under bfloat16 the output then moves slightly from the default scan's, towards the
float32 render, because the fast scan runs the depthwise convolution in float32. A process's first
render loads the kernels, about a second, and a machine's first compiles them, a few seconds more. `VoiceIsolator(..., fast_scan=False)`, `--no-fast-scan` or
`VOICE_ISOLATION_FAST_SCAN=0` keeps the default code, offline and in streams, whose output the
kernels also move by a rounding; a kernel that does not run the first time gives way to the default
code with a warning.
`isolator.optimize_offline(window_batch=8, compile_mode="max-autotune-no-cudagraphs")` also renders
eight windows per forward, lets the kernel tune itself to the checkpoint's windows (a benchmark of a
few seconds once per process, for about 8 % on long files) and compiles the blocks; keep bfloat16 and
the 8 s / 2 s windows with it.
Compiling takes minutes per window shape, so skip `compile_mode` for short jobs. On the command
line: `--compile` (`torch.compile`) and `--window-batch`. `isolator.optimize_streaming()`, or `--optimize` with
`--mode streaming`, replays the blocks of a file's stream as CUDA graphs, with the same output: about
eight times the plain stream's speed. A live session takes `stream(cuda_graphs=True)`.
On a CPU, `optimize_offline()` and `--optimize` run the scans as C compiled once
with the system's C compiler (kept under `~/.cache/inworld-voice-isolation`, or `VOICE_ISOLATION_CACHE`):
about 1.7 times as fast on 8 to 16 threads, the output equal to rounding; without a compiler nothing changes.
In float32 on an Ampere or newer GPU, `torch.set_float32_matmul_precision("high")` (PyTorch's own,
process-wide switch) makes the isolator about a third faster, within 80 dB of the float32 output.
The Triton kernels on an NVIDIA GPU are the one default among these; the others are opt-in. Without them and with `fast_scan=False`, every output stays bit for bit the plain code's.
