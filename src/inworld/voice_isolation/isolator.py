# Copyright 2026 Inworld AI
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""VoiceIsolator, the public inference API, in offline or streaming mode."""

from collections import abc
import contextlib
import dataclasses
import functools
import json
import os
import warnings

import numpy as np
import torch

from inworld.voice_isolation import audio as audio_lib
from inworld.voice_isolation import model as modeling
from inworld.voice_isolation import registry
from inworld.voice_isolation import streaming
from inworld.voice_isolation.cuda import graphs

MODES = ("offline", "streaming")
PRECISIONS = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}
# "auto": the training precision, bfloat16 autocast, on a CUDA device; float32
# elsewhere, where bfloat16 autocast is slow or unsupported
DEFAULT_PRECISION = "auto"
STREAM_PIECE_SECONDS = 0.5
STREAM_BATCH = 16
STREAM_WINDOW_FRAMES = 600
STREAM_CROSSFADE_FRAMES = 200
# says yes or no to the faster offline scan, and no to a stream's kernels, for
# every isolator that is not told by its caller: 1 or 0
FAST_SCAN_ENV = "VOICE_ISOLATION_FAST_SCAN"

# the first PyTorch whose MPS backend runs both released models and matches the
# CPU: 2.2 lacks the FFT ops, 2.3 streams wrong output, 2.4 and 2.5 fail
# offline (unsupported dtype, missing unfold_backward)
MPS_MIN_TORCH = "2.6"


def _asked_fast_scan() -> bool | None:
    """What ``VOICE_ISOLATION_FAST_SCAN`` says about the faster offline scan:
    True, False, or None when it is unset."""
    value = os.environ.get(FAST_SCAN_ENV, "").strip().lower()
    if not value:
        return None
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{FAST_SCAN_ENV} must be 1 or 0, got {value!r}.")


@functools.cache
def _mps_fft_matches_cpu() -> bool:
    """Whether an FFT round trip on MPS runs and agrees with the CPU.

    Catches the macOS releases whose Metal backend lacks the FFT.
    """
    x = torch.linspace(-1.0, 1.0, 64)
    try:
        y = torch.fft.irfft(torch.fft.rfft(x.to("mps")), n=64).cpu()
    except (RuntimeError, NotImplementedError):
        return False
    return bool(torch.allclose(y, x, atol=1e-5))


def default_device() -> torch.device:
    """Returns the device a VoiceIsolator uses when none is given.

    CUDA when available; else Apple's Metal backend (MPS) when available on
    PyTorch ``MPS_MIN_TORCH`` or later and its FFT works; else the CPU. An
    explicit ``device="mps"`` is honoured on any version.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if (torch.backends.mps.is_available() and torch.torch_version.TorchVersion(
            torch.__version__) >= MPS_MIN_TORCH and _mps_fft_matches_cpu()):
        return torch.device("mps")
    return torch.device("cpu")


def _windows(window_frames: int | None, crossfade_frames: int | None,
             default: tuple) -> tuple:
    """Resolves the stream's windowing: None takes the default, 0 turns it off.

    Returns ``(window, crossfade)`` in frames, or ``(None, None)`` for the
    plain stream whose attention looks back over its whole cache.
    """
    window = default[0] if window_frames is None else int(window_frames)
    if not window:
        return None, None
    crossfade = default[1] if crossfade_frames is None else int(
        crossfade_frames)
    if not 0 < crossfade < window:
        raise ValueError(
            "crossfade_frames must be positive and shorter than window_frames.")
    return window, crossfade


_STATE_PREFIXES = ("_forward_module.", "module.", "model.", "isolator.")
_TRAINING_ONLY_PREFIXES = (
    "discriminator.",
    "disc.",
    "ema.",
    "optimizer.",
    "scheduler.",
    "enhance_decoder.",
    # the auxiliary decision head, trained beside the output and never served
    "decision_head.",
)


def _strip_prefixes(state: dict) -> dict:
    for p in _STATE_PREFIXES:
        if any(k.startswith(p) for k in state):
            state = {
                (k[len(p):] if k.startswith(p) else k): v
                for k, v in state.items()
            }
    return state


def _architecture(raw: dict, path: str) -> dict:
    """Finds the architecture dictionary inside a checkpoint's config."""
    config = raw.get("config")
    if isinstance(config, dict) and "modeling" in config:
        config = config["modeling"].get("compact_family")
    if not isinstance(config, dict) or "width" not in config:
        raise ValueError(
            f"{path}: no embedded architecture config; refusing to guess the"
            " architecture.")
    return config


def read_checkpoint(path: str) -> tuple[dict, dict]:
    """The architecture dictionary and the weights of a checkpoint.

    Supported: a ``.safetensors`` file whose metadata carries the config JSON
    (the release format), or a training checkpoint ``.pt``
    holding plain tensors and the embedded architecture config. The weights
    come with training wrapper prefixes stripped and training-side extras
    still among them; ``build_model`` sorts those out.
    """
    if path.endswith(".safetensors"):
        # pylint: disable-next=import-outside-toplevel
        import safetensors.torch

        with safetensors.safe_open(path, framework="pt") as f:
            meta = f.metadata() or {}
        if "config" not in meta:
            raise ValueError(
                f"{path}: safetensors metadata lacks the 'config' entry.")
        return json.loads(meta["config"]), _strip_prefixes(
            safetensors.torch.load_file(path))
    try:
        raw = torch.load(path, map_location="cpu", weights_only=True)
    # torch raises several types here
    except Exception as e:  # pylint: disable=broad-exception-caught
        raise ValueError(
            f"{path}: not loadable as plain tensors ({type(e).__name__}); "
            "checkpoints are never unpickled with code execution enabled; "
            "export the weights to safetensors instead.") from e
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: unsupported checkpoint object {type(raw)}.")
    state = raw.get("model") or raw.get("state_dict") or raw
    return _architecture(raw, path), _strip_prefixes(state)


def build_model(
        architecture: dict,
        state: dict,
        path: str,
        device: str | torch.device = "cpu") -> modeling.VoiceIsolatorNetwork:
    """The isolator of ``architecture`` carrying ``state``, in eval mode.

    ``path`` names the checkpoint in error messages. Every learned weight must
    be present; only training-side extras may be spare.
    """
    config = modeling.VoiceIsolatorConfig.from_dict(architecture)
    model = modeling.VoiceIsolatorNetwork(config)
    missing, unexpected = model.load_state_dict(state, strict=False)
    _check_state_keys(path, missing, unexpected)
    return model.to(device).eval()


def load_model(
        path: str,
        device: str | torch.device = "cpu") -> modeling.VoiceIsolatorNetwork:
    """Builds the isolator's network from a checkpoint, with its architecture.

    The architecture is always taken from the checkpoint (see
    ``read_checkpoint``), never from arguments.
    """
    architecture, state = read_checkpoint(path)
    return build_model(architecture, state, path, device)


def _check_state_keys(path: str, missing: list[str],
                      unexpected: list[str]) -> None:
    """Requires every learned weight; only training-side extras may be spare."""
    spare = [k for k in unexpected if not k.startswith(_TRAINING_ONLY_PREFIXES)]
    if missing or spare:
        raise RuntimeError(
            f"{path}: checkpoint does not match the architecture: "
            f"{len(missing)} missing key(s) {missing[:4]}, "
            f"{len(spare)} unexpected key(s) {spare[:4]}.")


class VoiceIsolator:
    """Isolates voices at 48 kHz, offline for best quality or streaming.

    Example:
        from inworld import voice_isolation
        isolator = voice_isolation.VoiceIsolator("inworld/voice-isolator-v1.5")
        voice = isolator.isolate(wav, sample_rate)

    The constructor takes the Hub repository id (``mode`` picks its
    checkpoint), a registry name, an ``hf://`` spec, a local checkpoint path
    or a loaded network; ``load`` is the same call with the arguments
    documented.

    ``mode="streaming"`` runs a causal checkpoint such as
    ``voice-isolator-v1-realtime``
    (or a dual-mode one, the same weights run causally) with a trained
    look-ahead of ``lookahead_frames`` frames: ``isolate`` then runs the
    stream itself over the clip, exactly what a live session gives, and
    ``stream()`` returns such a session for audio that arrives in pieces.
    Offline, ``offline_passes`` runs the model again over its own output, in
    the same chunks and precision: the checkpoint's own count unless one is
    passed, one for the released files.

    A checkpoint with a voice-policy knob, such as ``voice-isolator-v1.5``,
    isolates by ``policy``: ``foreground`` keeps the main speaker, ``both``
    keeps the people talking with them too, and ``vocals`` keeps the sung
    voices of a music recording. ``policies`` lists what the checkpoint
    offers and ``policy`` reads or moves the knob. At ``vocals`` a
    two-channel recording stays stereo, and ``separate`` returns the
    accompaniment beside the vocals.

    On an NVIDIA GPU with Triton, offline rendering runs the Mamba scans as
    one Triton kernel each, about four times faster than the default scan;
    under bfloat16 the output then differs from the default scan's by a
    rounding (``VoiceIsolatorNetwork.use_fast_scan``). ``fast_scan=False``, or
    ``VOICE_ISOLATION_FAST_SCAN=0`` in the environment, keeps the default
    scan; ``fast_scan=True`` also asks for the compiled C scan on a CPU, as
    ``optimize_offline`` does. A live stream there runs its scans and time
    attention as Triton kernels too, unless ``fast_scan=False`` or the
    environment turns them off (``stream``). A kernel nobody asked for never
    costs a render or a stream: if it does not run the first time, the
    isolator warns and keeps the default code from then on.
    """

    def __init__(
        self,
        model: modeling.VoiceIsolatorNetwork | str = registry.REPO_ID,
        stage2: None = None,
        device: str | torch.device | None = None,
        precision: str = DEFAULT_PRECISION,
        mode: str = "offline",
        lookahead_frames: int = 0,
        block_frames: int = 4,
        cache_frames: int | None = None,
        window_frames: int | None = None,
        crossfade_frames: int | None = None,
        offline_passes: int | None = None,
        policy: str | None = None,
        fast_scan: bool | None = None,
    ) -> None:
        # The digest-bound benchmark helpers still pass stage2=None.
        if stage2 is not None:
            raise ValueError("Stage-2 restoration is not supported; use"
                             " isolate() with a released model.")
        if precision != "auto" and precision not in PRECISIONS:
            raise ValueError(
                f"precision must be 'auto' or one of {sorted(PRECISIONS)},"
                f" got {precision!r}")
        self.device = torch.device(device) if device else default_device()
        if isinstance(model, str):
            model = load_model(registry.resolve(model, mode), self.device)
        if precision == "auto":
            precision = "bf16" if self.device.type == "cuda" else "fp32"
        self.precision = precision
        self.model = model.to(self.device).eval()
        self.offline_passes = _passes(offline_passes, self.model.config, mode)
        self._check_vocals_passes()
        # what isolate()'s streams ask of stream(): its default until
        # optimize_streaming
        self._stream_kernels = None
        self._stream_graphs = False
        # whether stream() runs the kernels when its caller does not say;
        # None until a session asks
        self._kernels_by_default = None
        if block_frames < 1:
            raise ValueError("block_frames must be at least 1.")
        self.block_frames = block_frames
        if cache_frames is not None and cache_frames < 1:
            raise ValueError("cache_frames must be at least 1.")
        self.cache_frames = cache_frames
        self.window_frames, self.crossfade_frames = _windows(
            window_frames, crossfade_frames,
            (STREAM_WINDOW_FRAMES, STREAM_CROSSFADE_FRAMES))
        self._mode = None
        self._lookahead = 0
        self.lookahead_frames = lookahead_frames
        self.mode = mode
        if policy is not None:
            self.policy = policy
        self._fast_scan_unproven = False
        self._choose_scan(fast_scan)

    def _choose_scan(self, fast_scan: bool | None) -> None:
        """Puts the offline scan in force: as ``fast_scan`` says, else as
        ``VOICE_ISOLATION_FAST_SCAN`` says, else the Triton kernel where the
        device has one and the default scan elsewhere. False keeps a stream's
        default code as well."""
        if fast_scan is None:
            fast_scan = _asked_fast_scan()
        if fast_scan is False:
            self._kernels_by_default = False
        # no tuning here: a render nobody asked to speed up never pauses to
        # benchmark the kernel; optimize_offline tunes it, for long jobs
        if fast_scan is None:
            self._fast_scan_unproven = self.model.use_fast_scan(allow_c=False,
                                                                autotune=False)
        else:
            self.model.use_fast_scan(fast_scan, autotune=False)

    @classmethod
    def load(
        cls,
        model: str = registry.REPO_ID,
        stage2: None = None,
        device: str | torch.device | None = None,
        precision: str = DEFAULT_PRECISION,
        mode: str = "offline",
        lookahead_frames: int = 0,
        block_frames: int = 4,
        cache_frames: int | None = None,
        window_frames: int | None = None,
        crossfade_frames: int | None = None,
        offline_passes: int | None = None,
        policy: str | None = None,
        fast_scan: bool | None = None,
    ) -> "VoiceIsolator":
        """Loads a released model, an ``hf://`` spec or a local checkpoint.

        The Hub repository id, ``inworld/voice-isolator-v1.5``, loads the
        checkpoint for ``mode``; a registry name loads one directly.
        An ``hf://<org>/<repo>/<file>[@<revision>]`` spec names any file on the
        Hub; local
        checkpoints may be a ``.safetensors`` file or a training ``.pt``.
        ``mode`` is "offline" (every frame sees its whole chunk) or
        "streaming" (causal, with ``lookahead_frames`` frames of look-ahead,
        one of the checkpoint's trained positions, processed ``block_frames``
        frames at a time, the time attention remembering ``cache_frames``
        frames, by default the checkpoint's attention window, else its
        training chunk). In streaming
        mode the time attention never looks back across a window of
        ``window_frames`` frames: a second lane starts ``crossfade_frames``
        before each boundary and the outputs blend over the crossfade
        (``streaming.Stream`` has the semantics), which keeps a long session
        from drifting. None takes the defaults (600 and 200 frames: 6 s
        windows with a 2 s crossfade); 0 turns the
        windows off, the attention then looking back over its whole cache.
        ``precision``
        "auto" (the default) runs the
        network under bfloat16 autocast on a CUDA device, the precision it
        was trained in, and in float32 elsewhere; "fp32", "fp16" or "bf16"
        force one. The STFT, the iSTFT and the selective scan stay in
        float32 in every case. ``offline_passes`` runs the offline model
        again over its own output: None takes the checkpoint's own count (one
        for the released files); each pass costs one offline render, so two
        double the time. Above one it applies to offline mode only.
        ``policy`` moves the voice-policy knob of a checkpoint that has one
        (``policies`` lists its positions); None keeps ``foreground``.
        ``fast_scan`` chooses the offline scan: None (the default) runs the
        Triton kernel on an NVIDIA GPU that has Triton and the default scan
        elsewhere, unless ``VOICE_ISOLATION_FAST_SCAN`` says 1 or 0; False
        keeps the default scan; True asks for the faster scan wherever there
        is one, the compiled C scan on a CPU included.
        """
        return cls(model,
                   stage2,
                   device,
                   precision=precision,
                   mode=mode,
                   lookahead_frames=lookahead_frames,
                   block_frames=block_frames,
                   cache_frames=cache_frames,
                   window_frames=window_frames,
                   crossfade_frames=crossfade_frames,
                   offline_passes=offline_passes,
                   policy=policy,
                   fast_scan=fast_scan)

    @property
    def policies(self) -> tuple[str, ...]:
        """The voice policies the checkpoint switches between.

        Empty for a checkpoint whose one policy is fixed in its weights, as
        in ``voice-isolator-v1``.
        """
        return self.model.voice_policies

    @property
    def policy(self) -> str | None:
        """The voice policy in force; None when the checkpoint has one only."""
        return self.model.voice_policy

    @policy.setter
    def policy(self, policy: str) -> None:
        """Moves the voice-policy knob to one of ``policies``."""
        if not self.policies:
            raise ValueError(
                "This checkpoint has one voice policy, fixed in its weights;"
                " choosing one needs a checkpoint with the knob, such as"
                " voice-isolator-v1.5.")
        if policy not in self.policies:
            raise ValueError(
                f"policy must be one of {self.policies}, got {policy!r}.")
        if policy == modeling.VOCALS and self.offline_passes > 1:
            raise ValueError(
                "The vocals policy renders in one pass; load the checkpoint"
                " with offline_passes=1.")
        self.model.set_policy(policy)

    def _check_vocals_passes(self) -> None:
        """The vocals policy renders in one pass, however it came to be in
        force: by the setter, on a network already moved to it, or with
        ``offline_passes`` changed afterwards."""
        if self.model.vocals and self.offline_passes > 1:
            raise ValueError(
                "The vocals policy renders in one pass; load the checkpoint"
                " with offline_passes=1.")

    @property
    def sample_rate(self) -> int:
        """The sample rate expected by the model, in Hz."""
        return self.model.config.sample_rate

    @property
    def frame_seconds(self) -> float:
        """The duration of one model frame, the unit of the look-ahead."""
        return self.model.config.hop_length / self.sample_rate

    @property
    def lookahead_choices(self) -> tuple[int, ...]:
        """The look-ahead positions, in frames, the checkpoint trained at."""
        config = self.model.config
        if config.lookahead_frames_choices:
            return config.lookahead_frames_choices
        return (config.lookahead_frames,) if config.causal else ()

    @property
    def mode(self) -> str:
        """The active inference mode: offline or streaming."""
        return self._mode

    @mode.setter
    def mode(self, mode: str) -> None:
        """Selects an inference mode supported by the loaded checkpoint."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}.")
        config = self.model.config
        if mode == "offline":
            if config.dual_mode:
                self.model.set_offline()
            elif config.causal:
                raise ValueError("This checkpoint only streams; load it with"
                                 " mode='streaming'.")
        else:
            if not self.lookahead_choices:
                raise ValueError(
                    "This checkpoint has no streaming mode: it was trained"
                    " offline only.")
            self.model.set_lookahead(self._lookahead)
        self._mode = mode

    @property
    def lookahead_frames(self) -> int:
        """The look-ahead of the streaming mode, in frames."""
        return self._lookahead

    @lookahead_frames.setter
    def lookahead_frames(self, frames: int) -> None:
        """Selects a trained look-ahead position for streaming inference."""
        if self.lookahead_choices and frames not in self.lookahead_choices:
            raise ValueError(
                f"lookahead_frames must be one of {self.lookahead_choices}"
                f" ({self.frame_seconds * 1000:g} ms each), got {frames}.")
        self._lookahead = frames
        if self._mode == "streaming":
            self.model.set_lookahead(frames)

    def optimize_offline(self,
                         window_batch: int = 8,
                         compile_mode: str | None = None) -> bool:
        """Speeds up offline rendering on an NVIDIA GPU or a CPU.

        Runs the Mamba scans through a faster kernel
        (``VoiceIsolatorNetwork.use_fast_scan``): the Triton kernel on an
        NVIDIA GPU, which is in force there already unless ``fast_scan`` was
        turned off, and compiled C on a CPU with a C compiler. On a GPU the
        kernel now also tunes itself to the checkpoint's own windows, a
        benchmark of a few seconds the first time a long clip renders. It
        also renders ``window_batch`` windows of a long clip per forward. With
        ``compile_mode``, for example ``"max-autotune-no-cudagraphs"``, it
        compiles the network's blocks and decoder on a GPU as well, which
        takes minutes per window shape and pays off over hours of audio. Use
        it with the default precision and the checkpoint's own window and
        overlap: 8 s and 2 s for ``voice-isolator-v1``. float16 renders NaN
        with this network, and shorter overlaps or longer windows change the
        output far more than this does.

        Only offline rendering changes. A stream, including one of a
        dual-mode checkpoint moved to streaming after this call, is not
        changed and stays eager (``optimize_streaming`` speeds it up). A
        checkpoint that only streams has nothing to optimize.

        The Triton scan runs the Mamba layers' depthwise convolution in
        float32. Under bfloat16 the offline output is therefore not bit for
        bit the default one: it moves slightly towards the float32 render.
        Under float32, and with the C scan on a CPU, the two agree to
        rounding.

        The C scan is compiled once per machine, into the user's cache
        directory. Without Triton on a GPU, without a C compiler on a CPU,
        and on another device, the network keeps its default scan and
        compiles nothing; ``window_batch`` still applies.

        Returns:
            Whether offline rendering now uses a faster scan.
        """
        if window_batch < 1:
            raise ValueError("window_batch must be at least 1.")
        self.model.window_batch = window_batch
        fast = self.model.use_fast_scan()
        # asked for: a kernel that fails now raises instead of falling back
        self._fast_scan_unproven = False
        if compile_mode and self.model.fast_scan == "triton":
            self.model.compile_backbone(compile_mode)
        return fast

    def optimize_streaming(self, cuda_graphs: bool = True) -> None:
        """Speeds up the streams ``isolate`` runs over whole clips on an
        NVIDIA GPU (``mode="streaming"``).

        Those streams run the Triton kernels by default already; with
        ``cuda_graphs`` each repeated block also replays as a CUDA graph,
        with the same output, where the stream can be graphed (see
        ``stream``). Where it cannot, the kernels run alone, also where
        ``fast_scan=False`` turned them off. Off CUDA or without Triton
        nothing changes.

        A session from ``stream()`` takes its own ``cuda_kernels`` and
        ``cuda_graphs`` and is not changed by this call.
        """
        self._stream_kernels = True
        self._stream_graphs = cuda_graphs

    def _stream_on_kernels(self) -> bool:
        """Whether ``stream`` runs the Triton kernels when its caller does
        not say: where the GPU has them and they run, decided once."""
        if self._kernels_by_default is None:
            self._kernels_by_default = (self.model.has_stream_kernels() and
                                        self._stream_kernels_run())
        return self._kernels_by_default

    def _stream_kernels_run(self) -> bool:
        """Streams a little silence through the kernels; where they fail and
        the default code does not, warns and returns False."""
        config = self.model.config
        # blocks of 16, 1 and 2 frames: the scan compiles one variant for a
        # multiple of 16 frames, one for a single frame and one for any other
        # count, and a session may run all three, whatever its block_frames
        blocks = (16, 1, 2)
        pieces = [frames * config.hop_length for frames in blocks]
        pieces[0] += config.n_fft // 2 - config.hop_length
        silence = torch.zeros(sum(pieces), device=self.device)

        def run(kernels: bool) -> None:
            session = self.stream(max(blocks), cuda_kernels=kernels)
            for piece in silence.split(pieces):
                session.push(piece)
            session.flush()

        try:
            run(kernels=True)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as error:  # pylint: disable=broad-exception-caught
            try:
                run(kernels=False)
            except Exception:  # the kernels were not the cause
                raise error from None
            warnings.warn(
                "The Triton kernels did not run on this machine"
                f" ({type(error).__name__}: {error}); the isolator streams"
                " with its default code instead. fast_scan=False, or"
                f" {FAST_SCAN_ENV}=0, skips the attempt.", RuntimeWarning)
            return False
        return True

    def latency_samples(self, block_frames: int | None = None) -> int:
        """The streaming mode's algorithmic latency in samples.

        The analysis window plus the look-ahead frames. ``block_frames`` is
        accepted for compatibility and changes nothing: a frame is computed
        as soon as its window is complete, so the block sets throughput, not
        latency.
        """
        del block_frames
        config = self.model.config
        return config.n_fft + config.hop_length * self._lookahead

    def _autocast(self):
        if PRECISIONS[self.precision] is None:
            return contextlib.nullcontext()
        return torch.autocast(self.device.type,
                              dtype=PRECISIONS[self.precision])

    def _stream_render(self, inp: torch.Tensor, lengths=None) -> torch.Tensor:
        """The stream over ``inp`` [batch, samples] in half-second pieces."""
        session = None
        if self._stream_graphs:
            try:
                session = self.stream(lengths=lengths, cuda_graphs=True)
            except ValueError:  # this stream cannot be graphed
                session = None
        if session is None:  # the session's own defaults
            session = self.stream(lengths=lengths,
                                  cuda_kernels=self._stream_kernels)
        piece = int(STREAM_PIECE_SECONDS * self.sample_rate)
        pieces = [
            session.push(inp[:, i:i + piece])
            for i in range(0, inp.shape[1], piece)
        ]
        pieces.append(session.flush())
        return torch.cat(pieces, dim=1).to(inp.device)

    def _prepare(self, audio, sample_rate) -> "_Prepared":
        """Makes a clip mono, at the model rate and on the device.

        Where the model takes stereo, a two-channel clip keeps both
        channels, as [2, samples].
        """
        if self.model.takes_stereo:
            x, channels_last = audio_lib.to_stereo(audio)
        else:
            x, channels_last = audio_lib.to_mono(audio), False
        if not x.numel():
            raise ValueError("The audio is empty: there is nothing to isolate.")
        if not torch.isfinite(x).all():
            raise ValueError("The audio contains NaN or infinite samples.")
        a = audio_lib.resample(x, sample_rate, self.sample_rate).to(self.device)
        return _Prepared(a, x.shape[-1], isinstance(audio, np.ndarray),
                         channels_last, x)

    def _finished(self, y, p: "_Prepared", sample_rate,
                  output_sample_rate) -> torch.Tensor:
        """A model output at the output rate and length, on the CPU."""
        y = audio_lib.fit_length(y.float(), p.a.shape[-1])
        out_sr = output_sample_rate or sample_rate
        y = audio_lib.resample(y.cpu(), self.sample_rate, out_sr)
        if out_sr == sample_rate:
            y = audio_lib.fit_length(y, p.n_in)
        return y

    @staticmethod
    def _returned(y: torch.Tensor, p: "_Prepared"):
        """A finished stem in the layout and the type the clip came in."""
        if p.channels_last:
            y = y.T.contiguous()
        return y.numpy() if p.as_numpy else y

    def _finish(self, y, p: "_Prepared", sample_rate, output_sample_rate):
        return self._returned(
            self._finished(y, p, sample_rate, output_sample_rate), p)

    def _separate(self, inp, chunk_kwargs, rest=False):
        """Runs the model over the prepared audio.

        In streaming mode the stream itself runs over the clip; the chunks
        of the offline render do not apply. With ``rest`` the result is the
        voice and, at the vocals policy, the accompaniment; at the other
        policies the second is None, and the caller takes the input less the
        voice at the output rate.
        """
        if self._mode == "streaming":
            if rest:
                raise RuntimeError("separate() needs mode='offline'.")
            batched = inp.ndim == 2
            out = self._stream_render(inp if batched else inp[None],
                                      chunk_kwargs.get("lengths"))
            return out if batched else out[0]
        self._check_vocals_passes()
        windows = {k: v for k, v in chunk_kwargs.items() if k != "lengths"}
        if not self._fast_scan_unproven:
            return self._offline(inp, windows, rest)
        # the first render through a kernel chosen by default: if the kernel
        # does not run here and the default scan does, keep the default scan
        try:
            out = self._offline(inp, windows, rest)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as error:  # pylint: disable=broad-exception-caught
            self.model.use_fast_scan(False)
            try:
                out = self._offline(inp, windows, rest)
            except Exception:  # the kernel was not the cause
                self.model.use_fast_scan(allow_c=False, autotune=False)
                raise error from None
            warnings.warn(
                "The Triton scan did not run on this machine"
                f" ({type(error).__name__}: {error}); the isolator renders"
                " with its default scan instead. fast_scan=False, or"
                f" {FAST_SCAN_ENV}=0, skips the attempt.", RuntimeWarning)
        self._fast_scan_unproven = False
        return out

    def _offline(self, inp, windows, rest):
        """The offline render of ``_separate``."""
        with torch.inference_mode(), self._autocast():
            if rest and self.model.vocals:
                return self.model.separate(inp, **windows)
            out = self.model.enhance(inp, **windows)
            # Each further pass reads the previous pass's output, in the
            # same chunks and precision.
            for _ in range(self.offline_passes - 1):
                out = self.model.enhance(out, **windows)
            return (out, None) if rest else out

    def _run(self,
             audio,
             sample_rate,
             output_sample_rate,
             chunk_kwargs,
             rest=False):
        p = self._prepare(audio, sample_rate)
        # a stereo clip [2, samples] is one row of the network's batch
        stereo = p.a.ndim == 2
        y = self._separate(p.a[None] if stereo else p.a, chunk_kwargs, rest)
        if not rest:
            return self._finish(y[0] if stereo else y, p, sample_rate,
                                output_sample_rate)
        voice, other = (None if stem is None else self._finished(
            stem[0] if stereo else stem, p, sample_rate, output_sample_rate)
                        for stem in y)
        if other is None:
            # the input less the voice, taken at the output rate: the two
            # then add up to the input there, whatever the rate
            aligned = audio_lib.resample(p.x.cpu(), sample_rate,
                                         output_sample_rate or sample_rate)
            other = audio_lib.fit_length(aligned, voice.shape[-1]) - voice
        return self._returned(voice, p), self._returned(other, p)

    def isolate_many(
        self,
        clips: abc.Sequence[np.ndarray | torch.Tensor],
        sample_rate: int,
        output_sample_rate: int | None = None,
        chunk_seconds: float | None = None,
        overlap_seconds: float | None = None,
    ) -> list[np.ndarray | torch.Tensor]:
        """Isolates several clips, one pass per group of equal lengths.

        Offline nothing is padded, so each result matches ``isolate`` up to the
        rounding of batched kernels. In streaming mode clips of similar length
        stream in lockstep, padded with silence at their ends, which a causal
        stream cannot see before it arrives; batching there multiplies
        throughput. Returns the outputs in input order. Every prepared clip
        sits on the device at once, so bound the list by the device's memory.
        """
        kw = _chunk_kwargs(chunk_seconds, overlap_seconds,
                           self.model.config.hop_length)
        prepared = [self._prepare(c, sample_rate) for c in clips]
        out = [None] * len(clips)
        if self._mode == "streaming":
            order = sorted(range(len(prepared)),
                           key=lambda i: -prepared[i].a.shape[-1])
            batches = [
                order[k:k + STREAM_BATCH]
                for k in range(0, len(order), STREAM_BATCH)
            ]
        else:
            groups: dict[tuple, list[int]] = {}
            for i, p in enumerate(prepared):
                groups.setdefault(tuple(p.a.shape), []).append(i)
            batches = list(groups.values())
        for idx in batches:
            longest = max(prepared[i].a.shape[-1] for i in idx)
            inp = torch.stack(
                [audio_lib.fit_length(prepared[i].a, longest) for i in idx])
            lengths = [prepared[i].a.shape[-1] for i in idx]
            y = self._separate(inp, dict(kw, lengths=lengths))
            for j, i in enumerate(idx):
                out[i] = self._finish(y[j], prepared[i], sample_rate,
                                      output_sample_rate)
        return out

    def isolate(
        self,
        audio: np.ndarray | torch.Tensor,
        sample_rate: int,
        output_sample_rate: int | None = None,
        chunk_seconds: float | None = None,
        overlap_seconds: float | None = None,
    ) -> np.ndarray | torch.Tensor:
        """Isolates the voice, at the input rate unless overridden.

        Offline, long audio runs in overlapping chunks (``chunk_seconds``,
        ``overlap_seconds``); in streaming mode the stream itself runs over the
        clip and the chunks do not apply. The voice is mono, whatever the
        input's channels. The ``vocals`` policy is the exception: a
        two-channel input keeps its channels, in the layout it came in
        ([2, samples] or [samples, 2]).
        """
        return self._run(
            audio,
            sample_rate,
            output_sample_rate,
            _chunk_kwargs(chunk_seconds, overlap_seconds,
                          self.model.config.hop_length),
        )

    def separate(
        self,
        audio: np.ndarray | torch.Tensor,
        sample_rate: int,
        output_sample_rate: int | None = None,
        chunk_seconds: float | None = None,
        overlap_seconds: float | None = None,
    ) -> tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor]:
        """Splits audio into the voice and the rest of it, offline.

        The voice is what ``isolate`` returns. At the ``vocals`` policy the
        rest is the accompaniment the checkpoint estimates; at the other
        policies it is the input, mixed down and at the output rate, less
        the voice: the background removed, so the two add up to that input.
        Both come in the shape and at the rate ``isolate`` gives.
        """
        if self._mode != "offline":
            raise RuntimeError("separate() needs mode='offline'.")
        return self._run(audio,
                         sample_rate,
                         output_sample_rate,
                         _chunk_kwargs(chunk_seconds, overlap_seconds,
                                       self.model.config.hop_length),
                         rest=True)

    def stream(self,
               block_frames: int | None = None,
               cache_frames: int | None = None,
               lengths: list[int] | None = None,
               window_frames: int | None = None,
               crossfade_frames: int | None = None,
               cuda_kernels: bool | None = None,
               cuda_graphs: bool = False) -> streaming.Stream:
        """Starts a streaming session (``mode="streaming"`` only).

        Push mono float samples at ``sample_rate`` in pieces of any size and
        receive the output samples that became final; ``flush`` returns the
        rest. Up to ``block_frames`` frames are computed together, a
        throughput knob: a frame is computed as soon as its analysis window
        is complete, so the block adds no latency. ``cache_frames`` bounds the
        time attention's past (the session's default, else the checkpoint's
        attention window, else its training chunk); a checkpoint with an
        attention window never looks further back than that, and for any
        other a longer memory than the model was trained with is outside its
        training distribution. ``window_frames`` and
        ``crossfade_frames`` bound the attention to windows with a crossfaded
        second lane: None keeps the session's, 0 turns the windows off. A
        batch of clips padded to one length passes ``lengths``, each clip's
        own.

        On an NVIDIA GPU with Triton, ``cuda_kernels`` runs the Mamba scans
        and the time attention as Triton kernels, the default there: a 20 ms
        push takes about half as long on an A100, and the output equals the
        default code's to float32 rounding, or to a bfloat16 rounding under
        bfloat16. Off CUDA and without Triton the default code runs. False
        keeps the default code, as ``fast_scan=False`` and
        ``VOICE_ISOLATION_FAST_SCAN=0`` do for every session that does not
        say. The first session that runs the kernels by default tries them
        on a little silence first: they are then compiled before live audio
        waits for them, and where they do not run, the isolator warns and
        its streams keep the default code.

        ``cuda_graphs`` implies ``cuda_kernels`` and also replays each
        repeated block as a CUDA graph, the same output with far fewer
        launches: windowed streams on CUDA with Triton 3 only (see
        ``cuda.graphs.GraphedStream``), and it raises ``ValueError``
        otherwise.
        """
        if self._mode != "streaming":
            raise RuntimeError(
                "stream() needs mode='streaming'; set the isolator's mode"
                " first.")
        window, crossfade = _windows(
            window_frames, crossfade_frames,
            (self.window_frames or 0, self.crossfade_frames or
             STREAM_CROSSFADE_FRAMES))
        if cuda_kernels is None:
            cuda_kernels = cuda_graphs or self._stream_on_kernels()
        kind = graphs.GraphedStream if cuda_graphs else streaming.Stream
        return kind(self.model,
                    block_frames=block_frames or self.block_frames,
                    cache_frames=cache_frames or self.cache_frames,
                    autocast_dtype=PRECISIONS[self.precision],
                    lengths=lengths,
                    window_frames=window,
                    crossfade_frames=crossfade,
                    cuda_kernels=cuda_kernels or cuda_graphs)


@dataclasses.dataclass
class _Prepared:
    """A clip ready for the model: audio on the device, length, type,
    whether two channels came last, and the clip at its own rate."""

    a: torch.Tensor
    n_in: int
    as_numpy: bool
    channels_last: bool = False
    x: torch.Tensor | None = None


def _passes(requested, config, mode: str) -> int:
    """Returns the offline passes: the checkpoint's own count unless one is
    requested, a requested count checked against the checkpoint and the
    mode."""
    if requested is None:
        return config.offline_passes
    if (isinstance(requested, bool) or not isinstance(requested, int) or
            requested < 1):
        raise ValueError("offline_passes must be a whole number of passes, at"
                         f" least 1, got {requested!r}.")
    if requested > 1 and (config.causal or mode == "streaming"):
        raise ValueError(
            "offline_passes above 1 applies to the offline mode of a"
            " two-sided or dual-mode checkpoint.")
    return requested


def _chunk_kwargs(chunk_seconds, overlap_seconds, min_samples: int) -> dict:
    """Returns the window settings to pass on, checked before any audio."""
    kw = {}
    if chunk_seconds is not None:
        kw["chunk_seconds"] = chunk_seconds
    if overlap_seconds is not None:
        kw["overlap_seconds"] = overlap_seconds
    modeling.window_samples(
        kw.get("chunk_seconds", 1.0),
        kw.get("overlap_seconds", 0.0),
        audio_lib.SR,
        min_samples,
    )
    return {k: float(v) for k, v in kw.items()}
