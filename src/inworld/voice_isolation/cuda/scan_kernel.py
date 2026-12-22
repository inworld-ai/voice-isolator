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
"""The selective scan as one Triton kernel, for NVIDIA GPUs.

The CUDA counterpart of the Metal kernel in ``scan``: each program keeps the
state of a tile of one row's channels in registers and walks the frames, so
a scan is one launch however many frames it covers, where the plain
recurrence launches several GPU operations per frame. It takes a carried
state and returns the last, so a stream's few new frames can use it as well
as a whole clip. The inputs are read in place, bfloat16 or float32 and
strided, and every product is float32. A whole clip's scan can also walk the
frames from the last to the first, leave the last state unwritten and store
its output in bfloat16: the offline network then flips nothing, writes no
state it would discard and casts nothing afterwards.

Under ``torch.compile`` the scan is one operator of the compiled graph
(``torch.library.custom_op``, PyTorch 2.4 or later); before that it runs
eagerly between two compiled pieces.

``scan.selective_scan`` runs it only when its caller passes ``use_triton``:
an offline render of ``VoiceIsolator`` on a CUDA device does by default,
and every other scan keeps the path it had before this module. Imported
only then, through ``cuda.kernel``: importing the package does not import
Triton, and importing this module with Triton but without a visible GPU
succeeds, since the autotuner, which needs a GPU driver, is built on the
first large scan.
"""

import functools
import typing

import torch
import triton
import triton.language as tl

from inworld.voice_isolation import cuda

# Triton 3 has tl.exp2; Triton 2 (PyTorch before 2.4) has it in tl.math.
_exp2 = getattr(tl, "exp2", None) or tl.math.exp2
LOG2_E = tl.constexpr(1.4426950408889634)

# Channels per program and warps for a scan too small to autotune: a
# stream's push, so a live call never pauses to benchmark configurations.
CHANNELS_PER_PROGRAM = 32
WARPS = 4
# Rows times frames from which a scan without a carried state autotunes its
# tile and warps, once per frame and channel count. Whole clips are far
# above it (an 8 s window's time axis is 43 x 801). One stream's push is far
# below, but a batch of streams' band scans is not, so a stream turns the
# autotuner off.
TUNED_WORK = 4096


@triton.jit
def _scan_kernel(u, delta, a, b, c, d, z, carried, y, last, frames, channels,
                 u_row, u_frame, u_channel, delta_row, delta_frame,
                 delta_channel, b_row, b_frame, b_state, c_row, c_frame,
                 c_state, z_row, z_frame, z_channel, states: tl.constexpr,
                 block_states: tl.constexpr, gated: tl.constexpr,
                 carrying: tl.constexpr, backwards: tl.constexpr,
                 keeping: tl.constexpr, half: tl.constexpr, tile: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    channel = tl.program_id(1) * tile + tl.arange(0, tile)
    state = tl.arange(0, block_states)
    in_channels = channel < channels
    in_states = state < states
    both = in_channels[:, None] & in_states[None, :]
    # exp(x) as exp2(x log2(e)), with log2(e) folded into the rates once.
    rate = tl.load(a + channel[:, None] * states + state[None, :],
                   mask=both,
                   other=0.0) * LOG2_E
    skip = tl.load(d + channel, mask=in_channels, other=0.0)
    held = (row * channels + channel[:, None]) * states + state[None, :]
    if carrying:
        h = tl.load(carried + held, mask=both, other=0.0)
    else:
        h = tl.zeros((tile, block_states), dtype=tl.float32)
    for index in range(frames):
        if backwards:
            t = frames - 1 - index
        else:
            t = index
        step = tl.load(delta + row * delta_row + t * delta_frame +
                       channel * delta_channel,
                       mask=in_channels,
                       other=0.0).to(tl.float32)
        x = tl.load(u + row * u_row + t * u_frame + channel * u_channel,
                    mask=in_channels,
                    other=0.0).to(tl.float32)
        b_t = tl.load(b + row * b_row + t * b_frame + state * b_state,
                      mask=in_states,
                      other=0.0).to(tl.float32)
        c_t = tl.load(c + row * c_row + t * c_frame + state * c_state,
                      mask=in_states,
                      other=0.0).to(tl.float32)
        h = _exp2(step[:, None] * rate) * h + (step * x)[:, None] * b_t[None, :]
        out = tl.sum(h * c_t[None, :], axis=1) + x * skip
        if gated:
            g = tl.load(z + row * z_row + t * z_frame + channel * z_channel,
                        mask=in_channels,
                        other=0.0).to(tl.float32)
            out = out * (g * tl.sigmoid(g))
        if half:
            tl.store(y + (row * frames + t) * channels + channel,
                     out.to(tl.bfloat16),
                     mask=in_channels)
        else:
            tl.store(y + (row * frames + t) * channels + channel,
                     out,
                     mask=in_channels)
    if keeping:
        tl.store(last + held, h, mask=both)


@functools.cache
def _autotuned():
    """The kernel under its autotuner, built on first use.

    ``triton.autotune`` initializes the GPU driver, which raises in a
    process that sees no GPU, so it can't run at import.
    """
    return triton.autotune(
        configs=[
            triton.Config({"tile": tile}, num_warps=warps)
            for tile in (16, 32, 64)
            for warps in (1, 2, 4)
        ],
        key=["frames", "channels"],
    )(_scan_kernel)


def _launch(u: torch.Tensor, delta: torch.Tensor, a: torch.Tensor,
            b: torch.Tensor, c: torch.Tensor, d: torch.Tensor,
            z: typing.Optional[torch.Tensor],
            state: typing.Optional[torch.Tensor], autotune: bool,
            backwards: bool, keeping: bool,
            half: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Launches the kernel; returns the output and the last state, the
    latter empty when it is not kept."""
    batch, frames, channels = u.shape
    states = a.shape[-1]
    y = torch.empty(batch,
                    frames,
                    channels,
                    dtype=torch.bfloat16 if half else torch.float32,
                    device=u.device)
    last = torch.empty((batch, channels, states) if keeping else (0,),
                       dtype=torch.float32,
                       device=u.device)
    if not batch * channels:
        return y, last
    carried = None if state is None else state.float().contiguous()
    gate = u if z is None else z
    # a pointer the kernel is given and never follows stands in for a state
    # that is not carried in, or not kept
    arguments = (u, delta, a.float().contiguous(), b, c, d.float().contiguous(),
                 gate, y if carried is None else carried, y,
                 last if keeping else y, frames, channels, *u.stride(),
                 *delta.stride(), *b.stride(), *c.stride(), *gate.stride())
    options = dict(states=states,
                   block_states=triton.next_power_of_2(states),
                   gated=z is not None,
                   carrying=carried is not None,
                   backwards=backwards,
                   keeping=keeping,
                   half=half,
                   **cuda.fusion(triton))
    with torch.cuda.device(u.device):
        if autotune and carried is None and batch * frames >= TUNED_WORK:

            def grid(meta):
                return (batch, triton.cdiv(channels, meta["tile"]))

            _autotuned()[grid](*arguments, **options)
        else:
            tiles = (batch, triton.cdiv(channels, CHANNELS_PER_PROGRAM))
            _scan_kernel[tiles](*arguments,
                                **options,
                                tile=CHANNELS_PER_PROGRAM,
                                num_warps=WARPS)
    return y, last


def _shapes(u: torch.Tensor, delta: torch.Tensor, a: torch.Tensor,
            b: torch.Tensor, c: torch.Tensor, d: torch.Tensor,
            z: typing.Optional[torch.Tensor],
            state: typing.Optional[torch.Tensor], autotune: bool,
            backwards: bool, keeping: bool,
            half: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """What ``_launch`` returns, in shape and dtype alone: all a compiler
    needs of the scan."""
    del delta, b, c, d, z, state, autotune, backwards
    batch, frames, channels = u.shape
    return (u.new_empty((batch, frames, channels),
                        dtype=torch.bfloat16 if half else torch.float32),
            u.new_empty((batch, channels, a.shape[-1]) if keeping else (0,),
                        dtype=torch.float32))


if hasattr(torch.library, "custom_op"):
    _scan = torch.library.custom_op("inworld_voice_isolation::selective_scan",
                                    _launch,
                                    mutates_args=())
    _scan.register_fake(_shapes)
else:
    _scan = torch.compiler.disable(_launch)


def selective_scan(
    u: torch.Tensor,
    delta: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
    z: torch.Tensor | None = None,
    state: torch.Tensor | None = None,
    *,
    autotune: bool = True,
    backwards: bool = False,
    keep_last: bool = True,
    out_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``scan.selective_scan`` on CUDA tensors, in one kernel launch.

    The inputs may be strided views in bfloat16 or float32; each is read in
    place and computed in float32. A large scan without a carried state
    autotunes its tile once per frame and channel count; a carried or small
    one uses a fixed tile, and so does every scan without ``autotune``: a
    stream passes False, so that a live call never pauses to benchmark and a
    CUDA graph records one kernel. It launches on the inputs' device.

    ``backwards`` walks the frames from the last to the first, each output
    at its own frame: what flipping the inputs, scanning and flipping the
    output gives. Without ``keep_last`` the last state is neither written
    nor returned (None). ``out_dtype`` is float32 or bfloat16, the output
    rounded as a cast afterwards would round it. The other arguments and the
    results are those of ``scan.selective_scan``: the last state is float32
    whatever the default dtype.

    Raises:
        ValueError: ``out_dtype`` is neither float32 nor bfloat16.
    """
    if out_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(
            f"out_dtype must be float32 or bfloat16, got {out_dtype}.")
    y, last = _scan(u, delta, a, b, c, d, z, state, autotune, backwards,
                    keep_last, out_dtype == torch.bfloat16)
    return y, (last if keep_last else None)
