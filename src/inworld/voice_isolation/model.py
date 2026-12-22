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
"""The isolator: a band-split dual-path network over the 48 kHz STFT.

Each frame's spectrum is cut into bands, every band becomes one token, and
blocks of time attention (rotary positions, exclusive self attention) and
dual-path Mamba (along time, then across bands) refine the tokens before
per-band heads predict a bounded complex mask and a bounded residual per
bin. A checkpoint is either two-sided (offline: every frame sees its whole
chunk; a dual-mode one also runs causally with the same weights) or causal
only (streaming: attention and the time scan are causal and the decoder's
output for a frame is read a trained number of frames later, the
look-ahead). A causal checkpoint may bound its time attention to a window of
frames (``attention_window_frames``); the stream keeps the same bound.

A two-sided checkpoint may carry a voice-policy knob: one learned row per
policy, added to every band token, chosen with ``set_policy``. Its speech
policies, ``foreground`` and ``both``, share every other weight. A vocals
branch adds a third policy, ``vocals``, for sung voices in music: its own
row, an adapter after every block, refiner blocks after the last one, its own
decoder and a decoder for the accompaniment, all skipped at the speech
policies, whose output they therefore never change. With the stereo exchange
the vocals policy takes both channels of a stereo recording and lets them
inform each other after every block.
"""

import dataclasses
import math

import torch

from inworld.voice_isolation import c_scan
from inworld.voice_isolation import scan

TRANSFORMER = "transformer"
MAMBA = "mamba"
BLOCK_TYPES = (TRANSFORMER, MAMBA)
FOREGROUND = "foreground"
BOTH = "both"
VOCALS = "vocals"
SPEECH_POLICIES = (FOREGROUND, BOTH)
EXCLUSIVE_AXES = ("both", "time", "band")
DEFAULT_BAND_PLAN = ((100, 1000), (250, 4000), (500, 8000), (1000, 16000),
                     (2000, 24000))
TRAINING_ONLY_FIELDS = frozenset({
    "activation_checkpointing",
    "checkpoint_every",
    "attention_backend",
    "offline_mode_prob",
    "dual_distill",
    "hint_sha256",
    "hint_bf16",
    "grid_width",
    "grid_hidden",
    "grid_kernel",
    "grid_stride",
    "grid_heads",
    "grid_qk_channels",
    "grid_output",
    "grid_normalize_input",
    "decision_head",
})

REQUIRED_VALUES = {
    "representation": "bands",
    "decoder_type": "complex_mask_residual",
    "hint_checkpoint": None,
}


@dataclasses.dataclass(frozen=True)
class VoiceIsolatorConfig:
    """Architecture of a checkpoint; always read from the checkpoint."""

    width: int = 320
    block_types: tuple[str, ...] = (TRANSFORMER, MAMBA, TRANSFORMER, MAMBA,
                                    TRANSFORMER, MAMBA, TRANSFORMER)
    num_heads: int = 8
    n_fft: int = 2048
    hop_length: int = 480
    sample_rate: int = 48000
    band_plan: tuple[tuple[int, int], ...] = DEFAULT_BAND_PLAN
    correction_bound: float = 0.5
    chunk_seconds: float = 12.0
    overlap_seconds: float = 2.0
    exclusive_self_attention: bool = True
    exclusive_axes: str = "time"
    mamba_state: int = 16
    mamba_conv: int = 4
    mamba_expand: int = 2
    causal: bool = False
    lookahead_frames: int = 0
    lookahead_frames_choices: tuple[int, ...] = ()
    dual_mode: bool = False
    mode_film: bool = False
    attention_window_frames: int = 0
    offline_passes: int = 1
    voice_policy_knob: bool = False
    two_stem_vocals: bool = False
    vocals_gated_branch: bool = False
    vocals_refine_blocks: int = 0
    stereo_cross_channel: bool = False
    vocals_chunk_seconds: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "block_types", tuple(self.block_types))
        object.__setattr__(self, "band_plan",
                           tuple(tuple(pair) for pair in self.band_plan))
        object.__setattr__(self, "lookahead_frames_choices",
                           tuple(self.lookahead_frames_choices))
        if self.width < 1 or self.num_heads < 1 or self.width % (
                2 * self.num_heads):
            raise ValueError(
                "width must be a positive multiple of twice num_heads.")
        if not self.block_types or any(
                kind not in BLOCK_TYPES for kind in self.block_types):
            raise ValueError(f"block_types must be drawn from {BLOCK_TYPES}.")
        if self.n_fft < 4 or self.n_fft % 2 or not (0 < self.hop_length <=
                                                    self.n_fft // 2):
            raise ValueError(
                "n_fft must be even and hop_length within (0, n_fft / 2].")
        if self.sample_rate < 1 or not self.band_plan or any(
                width < 1 or upto < 1 for width, upto in self.band_plan):
            raise ValueError("band_plan needs positive widths and limits.")
        if not 0 < self.correction_bound < 1:
            raise ValueError("correction_bound must lie in (0, 1).")
        if (self.chunk_seconds * self.sample_rate < self.n_fft or
                not 0 < self.overlap_seconds <= self.chunk_seconds / 2):
            raise ValueError(
                "chunk_seconds must cover one window and overlap_seconds lie"
                " in (0, chunk_seconds / 2].")
        if self.exclusive_axes not in EXCLUSIVE_AXES:
            raise ValueError(f"exclusive_axes must be one of {EXCLUSIVE_AXES}.")
        if min(self.mamba_state, self.mamba_conv, self.mamba_expand) < 1:
            raise ValueError("Mamba dimensions must be positive.")
        choices = self.lookahead_frames_choices
        if list(choices) != sorted(set(choices)) or (choices and
                                                     choices[0] < 0):
            raise ValueError(
                "lookahead_frames_choices must be distinct non-negative frame"
                " counts in ascending order.")
        if self.lookahead_frames < 0:
            raise ValueError("lookahead_frames cannot be negative.")
        if choices and self.lookahead_frames not in choices:
            raise ValueError(
                "lookahead_frames must be one of lookahead_frames_choices.")
        if (self.lookahead_frames > 0 or
                choices) and not (self.causal or self.dual_mode):
            raise ValueError("A look-ahead needs a causal or dual-mode model.")
        if self.dual_mode and (self.causal or not choices):
            raise ValueError(
                "dual_mode builds a two-sided model switched per forward:"
                " leave causal off and list the streaming positions.")
        if self.mode_film and not choices:
            raise ValueError("mode_film needs lookahead_frames_choices.")
        if self.attention_window_frames < 0 or (self.attention_window_frames and
                                                not self.causal):
            raise ValueError(
                "attention_window_frames needs a causal model and cannot be"
                " negative.")
        if (isinstance(self.offline_passes, bool) or
                not isinstance(self.offline_passes, int) or
                self.offline_passes < 1):
            raise ValueError(
                "offline_passes must be a whole number of passes, at least 1.")
        if self.offline_passes > 1 and self.causal:
            raise ValueError(
                "A causal model streams in one pass: offline_passes above 1"
                " needs a two-sided or dual-mode model.")
        if self.voice_policy_knob and (self.causal or self.dual_mode or
                                       choices):
            raise ValueError(
                "voice_policy_knob needs a two-sided model without streaming"
                " positions.")
        if self.two_stem_vocals != self.vocals_gated_branch:
            raise ValueError(
                "This package implements the vocals policy as the gated"
                " branch: two_stem_vocals and vocals_gated_branch go together.")
        if self.vocals_gated_branch and not self.voice_policy_knob:
            raise ValueError("The vocals branch needs voice_policy_knob.")
        if (isinstance(self.vocals_refine_blocks, bool) or
                not isinstance(self.vocals_refine_blocks, int) or
                self.vocals_refine_blocks < 0):
            raise ValueError(
                "vocals_refine_blocks must be a whole number, at least 0.")
        if (self.vocals_refine_blocks or self.stereo_cross_channel or
                self.vocals_chunk_seconds) and not self.vocals_gated_branch:
            raise ValueError("vocals_refine_blocks, stereo_cross_channel and"
                             " vocals_chunk_seconds need the vocals branch.")
        if self.vocals_chunk_seconds and (
                self.vocals_chunk_seconds * self.sample_rate < self.n_fft or
                self.overlap_seconds > self.vocals_chunk_seconds / 2):
            raise ValueError(
                "vocals_chunk_seconds must cover one window and twice"
                " overlap_seconds.")

    @property
    def voice_policies(self) -> tuple[str, ...]:
        """The policies the checkpoint switches between, in knob order.

        Empty for a checkpoint whose one policy is fixed in its weights.
        """
        if not self.voice_policy_knob:
            return ()
        return SPEECH_POLICIES + ((VOCALS,) if self.vocals_gated_branch else ())

    @classmethod
    def from_dict(cls, raw: dict) -> "VoiceIsolatorConfig":
        """Builds the config from a checkpoint's architecture dictionary.

        Training-only fields are ignored; a value this package does not
        implement is refused rather than guessed.
        """
        known = {f.name for f in dataclasses.fields(cls)}
        for name, value in REQUIRED_VALUES.items():
            if raw.get(name, value) != value:
                raise ValueError(
                    f"This package implements {name}={value!r}, not"
                    f" {raw[name]!r}.")
        unknown = sorted(
            name for name, value in raw.items()
            if name not in known and name not in TRAINING_ONLY_FIELDS and
            name not in REQUIRED_VALUES and value not in (0, False, None, "",
                                                          [], {}))
        if unknown:
            raise ValueError(
                "Checkpoint config uses fields this package does not"
                f" implement: {unknown}. Upgrade inworld-voice-isolation.")
        return cls(**{name: raw[name] for name in known if name in raw})

    def to_dict(self) -> dict:
        """The config as plain JSON-ready values."""
        return dataclasses.asdict(self)


def band_edges(config: VoiceIsolatorConfig) -> list[tuple[int, int]]:
    """Bin ranges [start, end) of the bands, covering every bin once."""
    n_bins = config.n_fft // 2 + 1
    hz_per_bin = config.sample_rate / config.n_fft
    edges: list[tuple[int, int]] = []
    start = 0
    for width_hz, upto_hz in config.band_plan:
        width = max(1, round(width_hz / hz_per_bin))
        upto = min(n_bins, round(upto_hz / hz_per_bin))
        while start < upto:
            end = min(start + width, upto)
            edges.append((start, end))
            start = end
    if start < n_bins:
        edges.append((start, n_bins))
    return edges


def rope_tables(frames: int, head_dim: int, device,
                dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosine and sine tables [frames, head_dim / 2] of rotary positions."""
    half = head_dim // 2
    inv = 10000.0**(-torch.arange(0, half, device=device, dtype=torch.float32) /
                    half)
    pos = torch.arange(frames, device=device, dtype=torch.float32)
    angles = torch.outer(pos, inv)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor,
               sin: torch.Tensor) -> torch.Tensor:
    """Rotates ``x`` [batch, heads, frames, head_dim] by the tables."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c, s = cos[None, None], sin[None, None]
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)


def exclusive(output: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Removes each token's component along its own value, in float32."""
    o32, v32 = output.float(), value.float()
    coefficient = (o32 * v32).sum(-1, keepdim=True) / (v32 * v32).sum(
        -1, keepdim=True).clamp_min(1e-6)
    return (o32 - coefficient * v32).to(output.dtype)


def bounded_correction(raw: torch.Tensor, reference: torch.Tensor,
                       bound: float) -> torch.Tensor:
    """Bounds each complex correction's magnitude relative to its bin."""
    components = torch.tanh(raw.float())
    norm = torch.linalg.vector_norm(components, dim=-1,
                                    keepdim=True).clamp(min=1)
    return components / norm * (bound * reference.abs()[..., None])


def window_mask(frames: int, window: int, device) -> torch.Tensor:
    """[frames, frames] causal mask that also drops keys ``window`` or more
    frames behind the query: each frame sees itself and the ``window - 1``
    frames before it."""
    positions = torch.arange(frames, device=device)
    lag = positions[:, None] - positions[None, :]
    return (lag >= 0) & (lag < window)


class _TimeAttention(torch.nn.Module):
    """Self attention along time with rotary positions.

    ``window`` > 0 (causal only) bounds every frame's past to that many
    frames, itself included, the attention window the checkpoint was trained
    with; streaming keeps the same bound over its cache.
    """

    def __init__(self,
                 width: int,
                 num_heads: int,
                 exclusive_attention: bool,
                 window: int = 0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = width // num_heads
        self.exclusive = exclusive_attention
        self.window = window
        self.qkv = torch.nn.Linear(width, 3 * width)
        self.proj = torch.nn.Linear(width, width)

    def forward(self, x: torch.Tensor, causal: bool) -> torch.Tensor:
        batch, frames, width = x.shape
        qkv = self.qkv(x).view(batch, frames, 3, self.num_heads,
                               self.head_dim).permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(0)
        cos, sin = rope_tables(frames, self.head_dim, x.device, query.dtype)
        query, key = apply_rope(query, cos, sin), apply_rope(key, cos, sin)
        if causal and 0 < self.window < frames:
            output = torch.nn.functional.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=window_mask(frames, self.window, x.device))
        else:
            output = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, is_causal=causal)
        if self.exclusive:
            output = exclusive(output, value)
        return self.proj(output.transpose(1, 2).reshape(batch, frames, width))


class _TimeBlock(torch.nn.Module):
    """A pre-norm transformer layer along time."""

    def __init__(self, config: VoiceIsolatorConfig, exclusive_attention: bool):
        super().__init__()
        width = config.width
        self.norm1 = torch.nn.LayerNorm(width)
        self.attn = _TimeAttention(width, config.num_heads, exclusive_attention,
                                   config.attention_window_frames)
        self.norm2 = torch.nn.LayerNorm(width)
        self.ffn = torch.nn.Sequential(
            torch.nn.Linear(width, 4 * width),
            torch.nn.GELU(),
            torch.nn.Identity(),
            torch.nn.Linear(4 * width, width),
        )

    def forward(self, x: torch.Tensor, causal: bool) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), causal)
        return x + self.ffn(self.norm2(x))


class _BandTransformer(torch.nn.Module):
    """A pre-norm transformer layer across the bands of one frame."""

    def __init__(self, config: VoiceIsolatorConfig, exclusive_attention: bool):
        super().__init__()
        width = config.width
        self.exclusive = exclusive_attention
        self.self_attn = torch.nn.MultiheadAttention(width,
                                                     config.num_heads,
                                                     batch_first=True)
        self.linear1 = torch.nn.Linear(width, 4 * width)
        self.linear2 = torch.nn.Linear(4 * width, width)
        self.norm1 = torch.nn.LayerNorm(width)
        self.norm2 = torch.nn.LayerNorm(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, bands, width = x.shape
        heads = self.self_attn.num_heads
        qkv = torch.nn.functional.linear(self.norm1(x),
                                         self.self_attn.in_proj_weight,
                                         self.self_attn.in_proj_bias)
        qkv = qkv.view(batch, bands, 3, heads,
                       width // heads).permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(0)
        output = torch.nn.functional.scaled_dot_product_attention(
            query, key, value)
        if self.exclusive:
            output = exclusive(output, value)
        x = x + self.self_attn.out_proj(
            output.transpose(1, 2).reshape(batch, bands, width))
        return x + self.linear2(
            torch.nn.functional.gelu(self.linear1(self.norm2(x))))


class DualPathAttention(torch.nn.Module):
    """Attention along time within each band, then across bands."""

    def __init__(self, config: VoiceIsolatorConfig):
        super().__init__()
        on_time = config.exclusive_self_attention and config.exclusive_axes in (
            "both", "time")
        on_band = config.exclusive_self_attention and config.exclusive_axes in (
            "both", "band")
        self.time_transformer = _TimeBlock(config, on_time)
        self.band_transformer = _BandTransformer(config, on_band)

    def forward(self, x: torch.Tensor, causal: bool) -> torch.Tensor:
        batch, bands, frames, width = x.shape
        x = self.time_transformer(x.reshape(batch * bands, frames, width),
                                  causal)
        x = x.reshape(batch, bands, frames, width).permute(0, 2, 1, 3)
        x = self.band_transformer(x.reshape(batch * frames, bands, width))
        return x.reshape(batch, frames, bands, width).permute(0, 2, 1, 3)


class Mamba(torch.nn.Module):
    """One selective state-space layer, with a carried state for streams.

    ``fast_scan`` and ``c_scan``, False by default, are set by
    ``VoiceIsolatorNetwork.use_fast_scan``. A call with ``fast`` and without
    a carried state then runs, with ``fast_scan``, a float32 depthwise
    convolution and the Triton scan, backwards in place when ``backwards``
    is asked, and with ``c_scan`` the scan with ``use_c``. Only the network's
    offline forward passes ``fast``; the streaming engine never does. The
    Triton scan tunes itself only at the scan lengths in ``tuned_lengths``,
    none by default: tuning benchmarks the kernel once per length, a pause
    worth taking for a length that keeps coming back and for no other. A call
    with ``kernels`` runs its scan with ``use_triton`` as well, carried state
    or not, and never autotunes: only a stream started with ``cuda_kernels``
    passes it.
    """

    def __init__(self, width: int, state: int, convolution: int, expand: int):
        super().__init__()
        self.fast_scan = False
        self.c_scan = False
        self.tuned_lengths = frozenset()
        self._kept_rates = None
        inner = expand * width
        self.d_state = state
        self.dt_rank = math.ceil(width / 16)
        self.in_proj = torch.nn.Linear(width, 2 * inner, bias=False)
        self.conv1d = torch.nn.Conv1d(inner,
                                      inner,
                                      convolution,
                                      groups=inner,
                                      padding=convolution - 1)
        self.x_proj = torch.nn.Linear(inner,
                                      self.dt_rank + 2 * state,
                                      bias=False)
        self.dt_proj = torch.nn.Linear(self.dt_rank, inner)
        self.A_log = torch.nn.Parameter(
            torch.log(torch.arange(1, state + 1,
                                   dtype=torch.float32)).repeat(inner, 1))
        self.D = torch.nn.Parameter(torch.ones(inner))
        self.out_proj = torch.nn.Linear(inner, width, bias=False)

    def rates(self) -> torch.Tensor:
        """The states' decay rates [channels, state], negative, in float32:
        computed again only after ``A_log`` has changed or moved."""
        compiling = getattr(torch.compiler, "is_compiling", None)
        tracked = torch.is_grad_enabled() and self.A_log.requires_grad
        if tracked or (compiling is not None and compiling()):
            return -torch.exp(self.A_log.float())
        try:
            stamp = (self.A_log.device, self.A_log.data_ptr(),
                     self.A_log._version)  # pylint: disable=protected-access
        except RuntimeError:
            return -torch.exp(self.A_log.float())
        if self._kept_rates is None or self._kept_rates[0] != stamp:
            with torch.no_grad():
                self._kept_rates = (stamp, -torch.exp(self.A_log.float()))
        return self._kept_rates[1]

    def forward(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
        fast: bool = False,
        kernels: bool = False,
        backwards: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        if fast and state is None and self.fast_scan:
            return self._forward_fast(x, backwards), None
        if backwards:
            raise ValueError("Only the fast scan walks the frames backwards;"
                             " flip the frames for the default one.")
        frames = x.shape[1]
        xz = self.in_proj(x)
        u, z = xz.chunk(2, dim=-1)
        history = u.transpose(1, 2)
        if state is not None:
            history = torch.cat((state[0].to(history.dtype), history), dim=-1)
        convolved = torch.nn.functional.conv1d(
            history,
            self.conv1d.weight.to(history.dtype),
            self.conv1d.bias.to(history.dtype),
            padding=0 if state is not None else self.conv1d.padding[0],
            groups=self.conv1d.groups,
        )[..., :frames]
        needed = self.conv1d.kernel_size[0] - 1
        padded = torch.nn.functional.pad(history, (needed, 0))
        tail = padded[..., padded.shape[-1] - needed:]
        u = torch.nn.functional.silu(convolved).transpose(1, 2)
        dt, b, c = torch.split(self.x_proj(u),
                               [self.dt_rank, self.d_state, self.d_state],
                               dim=-1)
        delta = torch.nn.functional.softplus(
            torch.nn.functional.linear(dt, self.dt_proj.weight).float() +
            self.dt_proj.bias.float())
        y, ssm = scan.selective_scan(u,
                                     delta,
                                     -torch.exp(self.A_log.float()),
                                     b,
                                     c,
                                     self.D,
                                     z,
                                     None if state is None else state[1],
                                     use_triton=kernels,
                                     autotune=False,
                                     use_c=fast and state is None and
                                     self.c_scan)
        return self.out_proj(y.to(xz.dtype)), (tail, ssm)

    def _forward_fast(self, x: torch.Tensor, backwards: bool) -> torch.Tensor:
        """The forward from a zero state, its convolution and scan in float32.

        The depthwise convolution is a sum of shifted products in float32,
        the precision of the scan it feeds, and the scan reads its inputs in
        place, keeps no last state and writes its output in the layer's
        precision. With ``backwards`` the layer runs from the last frame to
        the first, each output at its own frame: what flipping the frames,
        running forwards and flipping back gives, the convolution's products
        summed in that order.
        """
        frames = x.shape[1]
        xz = self.in_proj(x)
        u, z = xz.chunk(2, dim=-1)
        weight = self.conv1d.weight[:, 0].float()
        needed = weight.shape[1] - 1
        if backwards:
            padded = torch.nn.functional.pad(u.float(), (0, 0, 0, needed))
            starts = range(needed, -1, -1)
        else:
            padded = torch.nn.functional.pad(u.float(), (0, 0, needed, 0))
            starts = range(needed + 1)
        convolved = self.conv1d.bias.float()
        for shift, start in enumerate(starts):
            convolved = convolved + (padded[:, start:start + frames] *
                                     weight[:, shift])
        u = torch.nn.functional.silu(convolved).to(xz.dtype)
        dt, b, c = torch.split(self.x_proj(u),
                               [self.dt_rank, self.d_state, self.d_state],
                               dim=-1)
        delta = torch.nn.functional.softplus(
            torch.nn.functional.linear(dt, self.dt_proj.weight).float() +
            self.dt_proj.bias.float())
        dtype = xz.dtype if xz.dtype == torch.bfloat16 else torch.float32
        y, _ = scan.selective_scan(u,
                                   delta,
                                   self.rates(),
                                   b,
                                   c,
                                   self.D,
                                   z,
                                   use_triton=True,
                                   autotune=frames in self.tuned_lengths,
                                   backwards=backwards,
                                   keep_last=False,
                                   out_dtype=dtype)
        return self.out_proj(y.to(xz.dtype))


class BidirectionalMamba(torch.nn.Module):
    """Forward and backward scans projected together; forward only if causal."""

    def __init__(self, width: int, state: int, convolution: int, expand: int,
                 causal: bool):
        super().__init__()
        self.causal = causal
        self.forward_blocks = Mamba(width, state, convolution, expand)
        self.backward_blocks = None if causal else Mamba(
            width, state, convolution, expand)
        self.output_proj = torch.nn.Linear(width if causal else 2 * width,
                                           width)
        self.norm = torch.nn.LayerNorm(width)

    def forward(self,
                x: torch.Tensor,
                causal: bool = False,
                fast: bool = False,
                kernels: bool = False) -> torch.Tensor:
        forward, _ = self.forward_blocks(x, fast=fast, kernels=kernels)
        if self.causal:
            return self.norm(self.output_proj(forward + x))
        if causal:
            return self.norm(
                self.output_proj(
                    torch.cat((forward + x, torch.zeros_like(x)), dim=-1)))
        if fast and self.backward_blocks.fast_scan:
            backward, _ = self.backward_blocks(x, fast=True, backwards=True)
        else:
            backward, _ = self.backward_blocks(x.flip(1),
                                               fast=fast,
                                               kernels=kernels)
            backward = backward.flip(1)
        return self.norm(
            self.output_proj(torch.cat((forward + x, backward + x), dim=-1)))


class DualPathMamba(torch.nn.Module):
    """Mamba along time within each band, then across bands."""

    def __init__(self, config: VoiceIsolatorConfig):
        super().__init__()
        arguments = (config.width, config.mamba_state, config.mamba_conv,
                     config.mamba_expand)
        self.time_mamba = BidirectionalMamba(*arguments, causal=config.causal)
        self.freq_mamba = BidirectionalMamba(*arguments, causal=False)

    def forward(self,
                x: torch.Tensor,
                causal: bool,
                fast: bool = False) -> torch.Tensor:
        batch, bands, frames, width = x.shape
        time = x.reshape(batch * bands, frames, width)
        time = time + self.time_mamba(time, causal, fast)
        frequency = time.reshape(batch, bands, frames,
                                 width).transpose(1, 2).reshape(
                                     batch * frames, bands, width)
        frequency = frequency + self.freq_mamba(frequency, fast=fast)
        return frequency.reshape(batch, frames, bands,
                                 width).transpose(1, 2).contiguous()


class _VocalsAdapter(torch.nn.Module):
    """A residual two-layer map of the band tokens, run at the vocals policy."""

    def __init__(self, width: int, expansion: int = 2):
        super().__init__()
        self.norm = torch.nn.LayerNorm(width)
        self.fc1 = torch.nn.Linear(width, width * expansion)
        self.act = torch.nn.GELU()
        self.fc2 = torch.nn.Linear(width * expansion, width)
        torch.nn.init.zeros_(self.fc2.weight)
        torch.nn.init.zeros_(self.fc2.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features + self.fc2(self.act(self.fc1(self.norm(features))))


class _StereoAdapter(torch.nn.Module):
    """Lets the two channels of a stereo recording inform each other.

    The rows come in pairs, left then right. Each channel adds one shared map
    of itself and of the other channel's difference from it, so swapping the
    channels of the input swaps them in the output.
    """

    def __init__(self, width: int):
        super().__init__()
        self.norm = torch.nn.LayerNorm(2 * width)
        self.proj = torch.nn.Linear(2 * width, width)
        torch.nn.init.zeros_(self.proj.weight)
        torch.nn.init.zeros_(self.proj.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        rows, bands, frames, width = features.shape
        pairs = features.reshape(rows // 2, 2, bands, frames, width)
        left, right = pairs[:, 0], pairs[:, 1]
        to_left = self.proj(self.norm(torch.cat((left, right - left), dim=-1)))
        to_right = self.proj(self.norm(torch.cat((right, left - right),
                                                 dim=-1)))
        return torch.stack((left + to_left, right + to_right),
                           dim=1).reshape(rows, bands, frames, width)


class _Decoder(torch.nn.Module):
    """Per-band heads: a complex mask and a residual for every bin."""

    def __init__(self, width: int, edges: list[tuple[int, int]]):
        super().__init__()
        self.edges = edges
        self.condition = torch.nn.Linear(2, 2 * width)
        self.register_buffer("controls",
                             torch.tensor([1.0, 0.0]),
                             persistent=False)
        torch.nn.init.zeros_(self.condition.weight)
        torch.nn.init.zeros_(self.condition.bias)
        self.heads = torch.nn.ModuleList()
        for start, end in edges:
            head = torch.nn.Sequential(
                torch.nn.LayerNorm(width),
                torch.nn.Linear(width, width),
                torch.nn.GELU(),
                torch.nn.Linear(width, 4 * (end - start)),
            )
            torch.nn.init.zeros_(head[-1].weight)
            torch.nn.init.zeros_(head[-1].bias)
            self.heads.append(head)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch, _, frames, _ = features.shape
        scale, shift = self.condition(self.controls).chunk(2, dim=-1)
        features = features * (1 + scale) + shift
        return torch.cat([
            head(features[:, index]).float().reshape(batch, frames, end - start,
                                                     4)
            for index, ((start, end),
                        head) in enumerate(zip(self.edges, self.heads))
        ],
                         dim=2).permute(0, 2, 1, 3)


def read_ahead(raw: torch.Tensor, frames: int) -> torch.Tensor:
    """The decoder's output for frame t taken from frame t + ``frames``.

    The last frame serves every frame beyond it.
    """
    total = raw.shape[2]
    index = (torch.arange(total, device=raw.device) + frames).clamp(max=total -
                                                                    1)
    return raw[:, :, index]


def window_samples(
    chunk_seconds: float,
    overlap_seconds: float,
    sample_rate: int,
    min_samples: int = 1,
) -> tuple[int, int]:
    """Returns the window and its crossfade in samples.

    The crossfade is capped at half the window.

    Raises:
        ValueError: A length is not a finite number, the window is shorter than
            ``min_samples``, or the crossfade is negative. Such settings would
            drop or blank audio.
    """
    lengths = {}
    for name, value in (
        ("chunk_seconds", chunk_seconds),
        ("overlap_seconds", overlap_seconds),
    ):
        try:
            lengths[name] = float(value)
        except (TypeError, ValueError):
            raise ValueError(
                f"{name} must be a number of seconds, not {value!r}") from None
        if not math.isfinite(lengths[name]):
            raise ValueError(f"{name} must be finite, not {value!r}")
    chunk = int(lengths["chunk_seconds"] * sample_rate)
    if chunk < min_samples:
        raise ValueError(f"chunk_seconds={chunk_seconds!r} is shorter than "
                         f"{1000 * min_samples / sample_rate:g} ms")
    if lengths["overlap_seconds"] < 0:
        raise ValueError(
            f"overlap_seconds must not be negative, not {overlap_seconds!r}")
    return chunk, min(int(lengths["overlap_seconds"] * sample_rate), chunk // 2)


class VoiceIsolatorNetwork(torch.nn.Module):
    """The isolator's network over one chunk of audio, in either of its modes.

    ``forward`` takes a batch of equally long mono clips at the model rate
    and returns the isolated voice; ``enhance`` renders clips of any length
    in overlapping chunks. A dual-mode checkpoint starts offline;
    ``set_lookahead`` moves it to one of its trained streaming positions and
    ``set_offline`` back. A checkpoint with a voice-policy knob starts at
    ``foreground``; ``set_policy`` moves it, and ``stems`` and ``separate``
    return the rest of the input beside the voice.
    """

    def __init__(self, config: VoiceIsolatorConfig) -> None:
        super().__init__()
        self.config = config
        self._positions = {}
        self.edges = band_edges(config)
        self.encoders = torch.nn.ModuleList([
            torch.nn.Sequential(
                torch.nn.LayerNorm(2 * (end - start)),
                torch.nn.Linear(2 * (end - start), config.width))
            for start, end in self.edges
        ])
        self.band_embedding = torch.nn.Parameter(
            torch.randn(len(self.edges), config.width) * 0.02)
        choices = config.lookahead_frames_choices
        if choices:
            positions = len(choices) + (1 if config.dual_mode else 0)
            self.lookahead_embedding = torch.nn.Embedding(
                positions, config.width)
            torch.nn.init.zeros_(self.lookahead_embedding.weight)
            self.register_buffer("lookahead_choices",
                                 torch.tensor(choices),
                                 persistent=False)
            default = (len(choices) if config.dual_mode else choices.index(
                config.lookahead_frames))
            self.register_buffer("lookahead_index",
                                 torch.tensor(default),
                                 persistent=False)
            if config.mode_film:
                self.mode_film = torch.nn.Embedding(
                    positions, 2 * len(config.block_types) * config.width)
                torch.nn.init.zeros_(self.mode_film.weight)
        self.blocks = torch.nn.ModuleList([
            DualPathAttention(config)
            if kind == TRANSFORMER else DualPathMamba(config)
            for kind in config.block_types
        ])
        self.denoise_decoder = _Decoder(config.width, self.edges)
        if config.voice_policy_knob:
            self.policy_embedding = torch.nn.Embedding(len(SPEECH_POLICIES),
                                                       config.width)
            torch.nn.init.zeros_(self.policy_embedding.weight)
            self.register_buffer("policy_index",
                                 torch.tensor(0),
                                 persistent=False)
        if config.vocals_gated_branch:
            self.vocals_policy_embedding = torch.nn.Parameter(
                torch.zeros(1, config.width))
            self.vocals_adapters = torch.nn.ModuleList(
                _VocalsAdapter(config.width) for _ in self.blocks)
            self.vocals_refiner = torch.nn.ModuleList(
                DualPathAttention(config)
                for _ in range(config.vocals_refine_blocks))
            if config.vocals_refine_blocks:
                self.vocals_refiner_gates = torch.nn.Parameter(
                    torch.zeros(config.vocals_refine_blocks, config.width))
            self.vocals_decoder = _Decoder(config.width, self.edges)
            self.accompaniment_decoder = _Decoder(config.width, self.edges)
        if config.stereo_cross_channel:
            self.stereo_adapters = torch.nn.ModuleList(
                _StereoAdapter(config.width) for _ in self.blocks)
            self.vocals_refiner_stereo = torch.nn.ModuleList(
                _StereoAdapter(config.width)
                for _ in range(config.vocals_refine_blocks))
        self.register_buffer("window",
                             torch.hann_window(config.n_fft),
                             persistent=False)
        self.window_batch = 1
        self._compiled = None

    def use_fast_scan(self,
                      enabled: bool = True,
                      allow_c: bool = True,
                      autotune: bool = True) -> bool:
        """Runs the Mamba layers' offline scans through a faster kernel: the
        Triton kernel on a CUDA device, compiled C on a CPU unless ``allow_c``
        is False.

        With ``autotune`` the Triton kernel tunes itself at the lengths that
        keep coming back, the band count and the frames of the checkpoint's
        own windows, by benchmarking nine configurations once per process and
        length (about a second each on an A100, for some 8 % on a long
        render). Every other length, and every length without ``autotune``,
        runs a fixed configuration, so a clip shorter than a window never
        waits for a benchmark.

        Only ``forward`` in offline mode uses it: a streaming position of a
        dual-mode checkpoint keeps the default scan, and a
        ``streaming.Stream`` has its own ``cuda_kernels``. On CUDA the kernel
        needs Triton, and its depthwise convolution runs in float32, so under
        bfloat16 autocast the offline output moves slightly, towards the
        float32 render (``scan.selective_scan`` with ``use_triton``). On a
        CPU the scan is compiled with the system's C compiler the first time
        (``c_scan``), and the output differs from the default scan's by
        float32 rounding. Without Triton or a compiler, on another device,
        and for a checkpoint that only streams, nothing changes.

        Returns:
            Whether offline forwards now use a faster scan.
        """
        layers = [m for m in self.modules() if isinstance(m, Mamba)]
        offline = bool(enabled and layers and not self.config.causal)
        fast = offline and scan.triton_available(self.window, layers[0].A_log)
        compiled = (offline and allow_c and not fast and
                    c_scan.available(self.window, layers[0].A_log))
        tuned = self.window_lengths() if fast and autotune else frozenset()
        for layer in layers:
            layer.fast_scan = fast
            layer.c_scan = compiled
            layer.tuned_lengths = tuned
        return fast or compiled

    def window_lengths(self) -> frozenset[int]:
        """The scan lengths a long offline render repeats: the band count,
        and the frames of the checkpoint's own windows, at every policy."""
        config = self.config
        seconds = {config.chunk_seconds, config.vocals_chunk_seconds} - {0}
        return frozenset({len(self.edges)} | {
            int(chunk * config.sample_rate) // config.hop_length + 1
            for chunk in seconds
        })

    @property
    def fast_scan(self) -> str:
        """The faster scan ``use_fast_scan`` put in force: ``"triton"``,
        ``"c"``, or ``""`` for none."""
        for layer in self.modules():
            if isinstance(layer, Mamba):
                return "triton" if layer.fast_scan else "c" * layer.c_scan
        return ""

    def has_stream_kernels(self) -> bool:
        """Whether a stream of this network can run its scans as the Triton
        kernel here: on a CUDA device with Triton, at a state size the kernel
        takes."""
        for layer in self.modules():
            if isinstance(layer, Mamba):
                return scan.triton_available(self.window, layer.A_log)
        return False

    def compile_backbone(self,
                         mode: str = "max-autotune-no-cudagraphs") -> None:
        """Compiles the blocks and the decoder heads with ``torch.compile``,
        and with them the modules of the vocals branch, where the checkpoint
        has one: its adapters, refiner blocks, stereo exchanges and two
        decoders.

        Only ``forward`` in offline mode runs the compiled modules; a
        streaming position and every ``streaming.Stream`` stay eager. The
        STFT, the iSTFT and the complex mask stay eager too, and so does the
        Triton scan; compile after ``use_fast_scan``, since the default scan's
        frame loop does not compile well. A module compiles when it first
        runs, so the vocals branch costs nothing until the vocals policy is
        used. Each new input shape compiles once more, which can take
        minutes; ``enhance`` keeps the shape fixed for clips longer than one
        window.
        """
        modules = [*self.blocks, self.denoise_decoder]
        if self.config.vocals_gated_branch:
            modules += [
                *self.vocals_adapters, *self.vocals_refiner,
                self.vocals_decoder, self.accompaniment_decoder
            ]
        if self.config.stereo_cross_channel:
            modules += [*self.stereo_adapters, *self.vocals_refiner_stereo]
        self._compiled = {
            module: torch.compile(module, dynamic=False, mode=mode)
            for module in modules
        }

    def _compiled_or(self, module: torch.nn.Module):
        """``module`` as an offline forward runs it: its compiled copy after
        ``compile_backbone``, itself before or at a streaming position."""
        if self._compiled is None or not self.offline:
            return module
        return self._compiled.get(module, module)

    @property
    def num_params(self) -> int:
        """The number of learned parameters in the network."""
        return sum(p.numel() for p in self.parameters())

    def _position(self, name: str) -> int:
        """The index buffer ``name`` as an integer, read from its device only
        after the buffer has changed: reading a CUDA tensor waits for the
        GPU, and a forward asks several times."""
        buffer = getattr(self, name)
        try:
            version = buffer._version  # pylint: disable=protected-access
        except RuntimeError:
            return int(buffer)
        kept = self._positions.get(name)
        if kept is None or kept[0] is not buffer or kept[1] != version:
            kept = (buffer, version, int(buffer))
            self._positions[name] = kept
        return kept[2]

    @property
    def offline(self) -> bool:
        """Whether every frame sees its whole chunk now."""
        if self.config.dual_mode:
            return self._position("lookahead_index") == len(
                self.config.lookahead_frames_choices)
        return not self.config.causal

    @property
    def lookahead_frames(self) -> int:
        """The look-ahead in force, zero offline."""
        if not self.config.lookahead_frames_choices:
            return self.config.lookahead_frames
        if self.offline:
            return 0
        return self.config.lookahead_frames_choices[self._position(
            "lookahead_index")]

    def set_lookahead(self, frames: int) -> int:
        """Moves to the trained streaming position with this look-ahead."""
        choices = self.config.lookahead_frames_choices
        if not choices:
            if frames != self.config.lookahead_frames or not self.config.causal:
                raise ValueError(
                    "This checkpoint has no streaming positions to choose from."
                )
            return frames
        if frames not in choices:
            raise ValueError(
                f"Look-ahead {frames} is not among the trained positions"
                f" {choices}.")
        self.lookahead_index.fill_(choices.index(frames))
        return frames

    def set_offline(self) -> None:
        """Returns a dual-mode checkpoint to its two-sided mode."""
        if not self.config.dual_mode:
            raise ValueError(
                "Only a dual-mode checkpoint switches between offline and"
                " streaming.")
        self.lookahead_index.fill_(len(self.config.lookahead_frames_choices))

    @property
    def voice_policies(self) -> tuple[str, ...]:
        """The policies ``set_policy`` takes; empty without the knob."""
        return self.config.voice_policies

    @property
    def voice_policy(self) -> str | None:
        """The policy in force, None for a checkpoint without the knob."""
        if not self.config.voice_policy_knob:
            return None
        return self.voice_policies[self._position("policy_index")]

    def set_policy(self, policy: str) -> str:
        """Moves the voice-policy knob to one of the checkpoint's policies."""
        if policy not in self.voice_policies:
            raise ValueError(
                f"Voice policy {policy!r} is not among this checkpoint's"
                f" policies {self.voice_policies}.")
        self.policy_index.fill_(self.voice_policies.index(policy))
        return policy

    @property
    def vocals(self) -> bool:
        """Whether the vocals policy is in force."""
        return self.voice_policy == VOCALS

    @property
    def takes_stereo(self) -> bool:
        """Whether stereo audio is taken now: the vocals policy of a
        checkpoint with the stereo exchange."""
        return self.vocals and self.config.stereo_cross_channel

    def policy_row(self) -> torch.Tensor:
        """The learned row [width] of the policy in force."""
        if self.vocals:
            return self.vocals_policy_embedding[0]
        return self.policy_embedding(self.policy_index)

    def default_window(self) -> tuple[float, float]:
        """The render window and crossfade in seconds: the checkpoint's own.

        A checkpoint may carry a window of its own for the vocals policy
        (``vocals_chunk_seconds``), which then applies while that policy is
        in force.
        """
        chunk = self.config.chunk_seconds
        if self.vocals and self.config.vocals_chunk_seconds:
            chunk = self.config.vocals_chunk_seconds
        return (chunk, self.config.overlap_seconds)

    def stft(self, audio: torch.Tensor) -> torch.Tensor:
        """Complex spectra [batch, bins, frames] of audio [batch, samples]."""
        with torch.autocast(device_type=audio.device.type, enabled=False):
            return torch.stft(
                audio.float(),
                n_fft=self.config.n_fft,
                hop_length=self.config.hop_length,
                window=self.window.float(),
                center=True,
                pad_mode="reflect" if audio.shape[-1] > self.config.n_fft //
                2 else "constant",
                return_complex=True,
            )

    def istft(self, spectrum: torch.Tensor, length: int) -> torch.Tensor:
        """Audio [batch, length] of complex spectra [batch, bins, frames]."""
        with torch.autocast(device_type=spectrum.device.type, enabled=False):
            return torch.istft(
                spectrum,
                n_fft=self.config.n_fft,
                hop_length=self.config.hop_length,
                window=self.window.float(),
                center=True,
                length=length,
            )

    def encode(self, spectrum: torch.Tensor) -> torch.Tensor:
        """Band tokens [batch, bands, frames, width] of the spectra."""
        components = torch.view_as_real(spectrum).permute(0, 2, 1, 3)
        features = torch.stack([
            encoder(components[:, :, start:end].flatten(2))
            for (start, end), encoder in zip(self.edges, self.encoders)
        ],
                               dim=1)
        features = features + self.band_embedding[None, :, None]
        if self.config.lookahead_frames_choices:
            features = features + self.lookahead_embedding(
                self.lookahead_index)[None, None, None]
        if self.config.voice_policy_knob:
            features = features + self.policy_row()[None, None, None]
        return features

    def film(self) -> torch.Tensor | None:
        """Per-block scale and shift [blocks, 2, width] of the position."""
        if not self.config.mode_film:
            return None
        return self.mode_film(self.lookahead_index).view(
            len(self.blocks), 2, self.config.width)

    def features(self,
                 spectrum: torch.Tensor,
                 stereo: bool = False) -> torch.Tensor:
        """Backbone features [batch, bands, frames, width] of the spectra.

        Offline, the blocks and the vocals branch's modules run compiled
        after ``compile_backbone`` and the Mamba blocks run the fast scan
        after ``use_fast_scan``. At the vocals policy each block is followed
        by its adapter and the refiner blocks follow the last one; with
        ``stereo`` the rows are pairs of channels, left then right, exchanged
        after every block.
        """
        causal = not self.offline
        run = self._compiled_or
        vocals = self.vocals
        features = self.encode(spectrum)
        film = self.film()
        for index, block in enumerate(self.blocks):
            if isinstance(block, DualPathMamba):
                features = run(block)(features, causal, not causal)
            else:
                features = run(block)(features, causal)
            if film is not None:
                features = features * (1 + film[index, 0]) + film[index, 1]
            if vocals:
                features = run(self.vocals_adapters[index])(features)
            if stereo:
                features = run(self.stereo_adapters[index])(features)
        if vocals:
            for index, block in enumerate(self.vocals_refiner):
                gate = self.vocals_refiner_gates[index].to(features.dtype)
                features = features + gate * (run(block)
                                              (features, causal) - features)
                if stereo:
                    features = run(self.vocals_refiner_stereo[index])(features)
        return features

    def correction(self, raw: torch.Tensor,
                   spectrum: torch.Tensor) -> torch.Tensor:
        """The complex change of the spectrum the decoder's output encodes."""
        mask_delta = torch.view_as_complex(
            (2 * torch.tanh(raw[..., :2])).contiguous())
        residual = bounded_correction(raw[..., 2:], spectrum,
                                      self.config.correction_bound)
        return spectrum * mask_delta + torch.view_as_complex(
            residual.contiguous())

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """Isolates floating-point mono audio shaped [batch, samples].

        Where ``takes_stereo`` holds, stereo audio [batch, 2, samples] is
        isolated too, in that shape.
        """
        return self.stems(audio, rest=False)[0]

    def stems(self,
              audio: torch.Tensor,
              rest: bool = True) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The voice in one chunk of audio and, with ``rest``, what is left.

        Both are shaped as ``audio``: mono [batch, samples], or stereo
        [batch, 2, samples] where ``takes_stereo`` holds. The rest is the
        input less the voice; at the vocals policy it is the accompaniment,
        that difference corrected by the accompaniment decoder.
        """
        stereo = (audio.ndim == 3 and audio.shape[1] == 2 and self.takes_stereo)
        shaped = stereo or audio.ndim == 2
        if not (shaped and audio.shape[-1] and audio.is_floating_point()):
            raise ValueError(
                "Expected nonempty floating-point mono audio [batch, samples]" +
                (" or stereo audio [batch, 2, samples]." if self.
                 takes_stereo else "."))
        mono = audio.reshape(-1, audio.shape[-1]) if stereo else audio
        spectrum = self.stft(mono)
        vocals = self.vocals
        decoder = self.vocals_decoder if vocals else self.denoise_decoder
        features = self.features(spectrum, stereo)
        raw = self._compiled_or(decoder)(features)
        if not self.offline and self.lookahead_frames:
            raw = read_ahead(raw, self.lookahead_frames)
        voice = mono + self.istft(self.correction(raw, spectrum),
                                  mono.shape[-1])
        other = None
        if rest:
            other = mono - voice
            if vocals:
                other = other + self.istft(
                    self.correction(
                        self._compiled_or(self.accompaniment_decoder)(features),
                        spectrum), mono.shape[-1])
            other = other.reshape(audio.shape)
        return voice.reshape(audio.shape), other

    def _stacked(self, audio: torch.Tensor, rest: bool) -> torch.Tensor:
        """The stems of one chunk stacked: [1 or 2, *audio.shape]."""
        if not rest:
            return self(audio)[None]
        return torch.stack(self.stems(audio))

    def _render_windows(self,
                        audio: torch.Tensor,
                        starts: list[int],
                        chunk: int,
                        rest: bool = False):
        """Yields each window's stems [stems, batch, ..., chunk], in
        ``starts`` order."""
        if self.window_batch < 1:
            raise ValueError("window_batch must be at least 1.")
        if self.window_batch == 1:
            for start in starts:
                yield self._stacked(audio[..., start:start + chunk], rest)
            return
        for first in range(0, len(starts), self.window_batch):
            group = starts[first:first + self.window_batch]
            if self._compiled is not None:
                group = group + group[-1:] * (self.window_batch - len(group))
            windows = torch.cat([audio[..., s:s + chunk] for s in group])
            rendered = self._stacked(windows, rest)
            rendered = rendered.view(rendered.shape[0], len(group),
                                     *audio.shape[:-1], chunk).transpose(0, 1)
            yield from rendered[:len(starts) - first]

    @torch.inference_mode()
    def enhance(
        self,
        audio: torch.Tensor,
        chunk_seconds: float | None = None,
        overlap_seconds: float | None = None,
    ) -> torch.Tensor:
        """Isolates ``[samples]`` or ``[batch, samples]`` of any length.

        Windows of ``chunk_seconds`` overlap by ``overlap_seconds`` with a
        linear crossfade; a clip no longer than one window is a single pass.
        Every window of a longer clip is a full one: the last ends at the
        clip's end, reaching back over the window before it, and fades in
        where that window fades out, so the tail keeps a whole window of
        context. The network renders ``window_batch`` windows per forward,
        one by default, so each window's output matches its own pass up to
        the rounding of batched kernels; after ``compile_backbone`` the last
        group repeats its final window to keep the compiled shape. Where
        ``takes_stereo`` holds, stereo audio [batch, 2, samples] is taken
        too.
        """
        return self._render(audio, chunk_seconds, overlap_seconds, False)[0]

    @torch.inference_mode()
    def separate(
        self,
        audio: torch.Tensor,
        chunk_seconds: float | None = None,
        overlap_seconds: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The voice and the rest of audio of any length, as ``stems``
        splits one chunk and in the windows of ``enhance``.

        Takes what ``enhance`` takes; the two stems come back in the shape
        of ``audio``.
        """
        voice, rest = self._render(audio, chunk_seconds, overlap_seconds, True)
        return voice, rest

    def _render(self, audio: torch.Tensor, chunk_seconds: float | None,
                overlap_seconds: float | None, rest: bool) -> torch.Tensor:
        """The stems [1 or 2, *audio.shape] of audio of any length."""
        default_chunk, default_overlap = self.default_window()
        chunk, overlap = window_samples(
            default_chunk if chunk_seconds is None else chunk_seconds,
            default_overlap if overlap_seconds is None else overlap_seconds,
            self.config.sample_rate,
            self.config.hop_length,
        )
        squeeze = audio.ndim == 1
        if squeeze:
            audio = audio[None]
        n = audio.shape[-1]
        if n <= chunk:
            out = self._stacked(audio, rest)
        else:
            out = audio.new_zeros(2 if rest else 1,
                                  *audio.shape,
                                  dtype=torch.float32)
            weight = audio.new_zeros(n, dtype=torch.float32)
            starts = list(range(0, n - chunk, chunk - overlap)) + [n - chunk]
            rendered = self._render_windows(audio, starts, chunk, rest)
            for index, start in enumerate(starts):
                end = start + chunk
                w = torch.ones(chunk, device=audio.device)
                if index > 0:
                    fade_in = starts[index - 1] + chunk - overlap - start
                    w[:fade_in] = 0.0
                    if overlap > 0:
                        w[fade_in:fade_in + overlap] = torch.linspace(
                            0.0, 1.0, overlap, device=audio.device)
                if overlap > 0 and end < n:
                    w[-overlap:] = torch.linspace(1.0,
                                                  0.0,
                                                  overlap,
                                                  device=audio.device)
                out[..., start:end] += next(rendered) * w
                weight[start:end] += w
            out = out / weight.clamp(min=1e-6)
        out = out.float()
        return out[:, 0] if squeeze else out
