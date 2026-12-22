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
"""The Triton scan against the frame-by-frame recurrence, and its dispatch."""

import os
import subprocess
import sys

import pytest
import torch

from inworld.voice_isolation import c_scan
from inworld.voice_isolation import cuda
from inworld.voice_isolation import isolator as isolator_lib
from inworld.voice_isolation import model
from inworld.voice_isolation import scan
from inworld.voice_isolation import streaming

SR = 48000


def _triton_scan_or_skip():
    if not torch.cuda.is_available():
        pytest.skip("the Triton scan runs on CUDA")
    pytest.importorskip("triton")
    # pylint: disable-next=import-outside-toplevel
    from inworld.voice_isolation.cuda import scan_kernel
    return scan_kernel


def _inputs(batch, frames, channels, state, seed=0):
    g = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, generator=g)

    return dict(
        u=rand(batch, frames, channels),
        delta=torch.nn.functional.softplus(rand(batch, frames, channels) * 2),
        a=-torch.exp(rand(channels, state)),
        b=rand(batch, frames, state),
        c=rand(batch, frames, state),
        d=rand(channels),
        z=rand(batch, frames, channels),
    )


def _cuda(kw, device="cuda"):
    return {k: None if v is None else v.to(device) for k, v in kw.items()}


def test_off_a_gpu_the_triton_request_takes_the_default_scan():
    kw = _inputs(2, 30, 5, 4)

    y, h = scan.selective_scan(**kw, use_triton=True)

    ref, href = scan.selective_scan_reference(**kw)
    assert not scan.triton_available(kw["u"], kw["a"])
    assert torch.allclose(y, ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h, href, atol=1e-5, rtol=1e-5)


def test_the_default_scan_never_asks_for_triton(monkeypatch):
    """Without ``use_triton`` the scan keeps its 1.0.0 paths."""

    def refuse():
        raise AssertionError("the default scan asked for Triton")

    monkeypatch.setattr(scan, "triton_kernel", refuse)
    monkeypatch.setattr(scan, "triton_available", lambda u, a: True)
    kw = _inputs(2, 30, 5, 4)

    y, _ = scan.selective_scan(**kw)
    y_carried, _ = scan.selective_scan(**kw, state=torch.randn(2, 5, 4))

    assert y.shape == y_carried.shape == kw["u"].shape


def test_triton_without_a_visible_gpu_imports_and_falls_back():
    """``triton.autotune`` needs a GPU driver; importing must not."""
    pytest.importorskip("triton")
    code = (
        "import torch\n"
        "from inworld.voice_isolation import scan\n"
        "from inworld.voice_isolation.cuda import scan_kernel\n"
        "assert scan.triton_kernel() is scan_kernel.selective_scan\n"
        "g = torch.Generator().manual_seed(0)\n"
        "u, z = torch.randn(2, 2, 9, 5, generator=g)\n"
        "delta = torch.rand(2, 9, 5, generator=g)\n"
        "a = -torch.rand(5, 4, generator=g)\n"
        "b, c = torch.randn(2, 2, 9, 4, generator=g)\n"
        "d = torch.randn(5, generator=g)\n"
        "assert not scan.triton_available(u, a)\n"
        "y, h = scan.selective_scan(u, delta, a, b, c, d, z, use_triton=True)\n"
        "ref, href = scan.selective_scan_reference(u, delta, a, b, c, d, z)\n"
        "assert torch.allclose(y, ref, atol=1e-5)\n"
        "assert torch.allclose(h, href, atol=1e-5)\n")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")

    result = subprocess.run([sys.executable, "-c", code],
                            env=env,
                            capture_output=True,
                            text=True,
                            check=False)

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("frames", [1, 2, 43, 46, 203])
@pytest.mark.parametrize("carried", [False, True])
@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("states", [3, 16])
def test_the_triton_scan_matches_the_recurrence(frames, carried, gated, states):
    triton_scan = _triton_scan_or_skip()
    kw = _inputs(3, frames, 37, states, seed=frames)
    if not gated:
        kw["z"] = None
    state = torch.randn(3, 37, states) if carried else None

    y, h = triton_scan.selective_scan(**_cuda(kw),
                                      state=None
                                      if state is None else state.cuda())

    ref, href = scan.selective_scan_reference(**kw, state=state)
    assert y.is_cuda and y.dtype == torch.float32 and y.shape == ref.shape
    assert torch.allclose(y.cpu(), ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h.cpu(), href, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("states", [3, 16])
def test_a_large_scan_autotunes_and_matches_the_recurrence(gated, states):
    triton_scan = _triton_scan_or_skip()
    kw = _inputs(64, 70, 37, states, seed=states)
    if not gated:
        kw["z"] = None
    assert 64 * 70 >= triton_scan.TUNED_WORK

    y, h = triton_scan.selective_scan(**_cuda(kw))

    ref, href = scan.selective_scan_reference(**kw)
    assert torch.allclose(y.cpu(), ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h.cpu(), href, atol=1e-5, rtol=1e-5)


def test_a_large_scan_told_not_to_autotune_keeps_the_fixed_tile(monkeypatch):
    """A stream's scans pass ``autotune=False``, whatever their size."""
    triton_scan = _triton_scan_or_skip()

    def refuse():
        raise AssertionError("a scan without autotune built the autotuner")

    monkeypatch.setattr(triton_scan, "_autotuned", refuse)
    kw = _inputs(64, 70, 37, 16, seed=7)
    assert 64 * 70 >= triton_scan.TUNED_WORK

    y, h = scan.selective_scan(**_cuda(kw), use_triton=True, autotune=False)

    ref, href = scan.selective_scan_reference(**kw)
    assert torch.allclose(y.cpu(), ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h.cpu(), href, atol=1e-5, rtol=1e-5)


def test_a_state_count_off_a_power_of_two_is_masked():
    triton_scan = _triton_scan_or_skip()
    kw = _inputs(3, 46, 37, 17, seed=7)
    state = torch.randn(3, 37, 17)

    y, h = triton_scan.selective_scan(**_cuda(kw), state=state.cuda())

    ref, href = scan.selective_scan_reference(**kw, state=state)
    assert torch.allclose(y.cpu(), ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h.cpu(), href, atol=1e-5, rtol=1e-5)


def test_the_triton_scan_reads_strided_half_precision_inputs():
    triton_scan = _triton_scan_or_skip()
    kw = _cuda(_inputs(2, 9, 40, 16, seed=3))
    packed = torch.cat((kw["b"], kw["c"]), -1).bfloat16()
    views = dict(kw,
                 u=kw["u"].bfloat16().transpose(1,
                                                2).contiguous().transpose(1, 2),
                 b=packed[..., :16],
                 c=packed[..., 16:],
                 z=kw["z"].bfloat16())

    y, h = triton_scan.selective_scan(**views)

    ref, href = scan.selective_scan_reference(**views)
    assert torch.allclose(y, ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h, href, atol=1e-5, rtol=1e-5)


def test_bfloat16_layer_views_match_the_default_scan():
    """The layout the Mamba layer passes: views into its projections."""
    triton_scan = _triton_scan_or_skip()
    torch.manual_seed(0)
    batch, frames, channels, states = 6, 801, 640, 16
    xz = torch.randn(batch, frames, 2 * channels, device="cuda").bfloat16()
    u, z = xz.chunk(2, dim=-1)
    projected = torch.randn(batch, frames, 40 + 2 * states,
                            device="cuda").bfloat16()
    _, b, c = torch.split(projected, [40, states, states], dim=-1)
    delta = torch.nn.functional.softplus(
        torch.randn(batch, frames, channels, device="cuda") - 2)
    a = -torch.arange(1, states + 1, device="cuda").float().repeat(channels, 1)
    d = torch.ones(channels, device="cuda")

    y, h = triton_scan.selective_scan(u, delta, a, b, c, d, z)

    ref, href = scan.selective_scan_reference(u, delta, a, b, c, d, z)
    assert (y - ref).abs().max() < 1e-4
    assert (h - href).abs().max() < 1e-5
    assert ((y - ref).norm() / ref.norm()) < 1e-6


def test_a_cuda_stream_splits_the_scan_anywhere(monkeypatch):
    _triton_scan_or_skip()
    monkeypatch.setattr(scan, "kernel", lambda: None)
    kw = _cuda(_inputs(2, 40, 6, 3, seed=1))
    whole, final = scan.selective_scan(**kw, use_triton=True)

    parts, state = [], None
    for start, stop in ((0, 1), (1, 17), (17, 18), (18, 40)):
        piece = {
            k: (v[:, start:stop] if v.ndim == 3 else v) for k, v in kw.items()
        }
        y, state = scan.selective_scan(**piece, state=state, use_triton=True)
        parts.append(y)

    ref, href = scan.selective_scan_reference(**kw)
    assert torch.allclose(torch.cat(parts, 1), whole, atol=1e-5)
    assert torch.allclose(state, final, atol=1e-5)
    assert torch.allclose(whole, ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(final, href, atol=1e-5, rtol=1e-5)


def test_the_triton_request_runs_ahead_of_mamba_ssm(monkeypatch):
    triton_scan = _triton_scan_or_skip()

    def refuse():
        raise AssertionError("use_triton reached the mamba_ssm path")

    monkeypatch.setattr(scan, "kernel", refuse)
    kw = _cuda(_inputs(2, 20, 6, 4, seed=2))

    y, h = scan.selective_scan(**kw, use_triton=True)

    ref, href = triton_scan.selective_scan(**kw)
    assert torch.equal(y, ref) and torch.equal(h, href)


def test_an_empty_batch_scans_to_nothing():
    triton_scan = _triton_scan_or_skip()
    kw = _cuda(_inputs(0, 5, 8, 4))

    y, h = triton_scan.selective_scan(**kw)

    assert y.shape == (0, 5, 8) and h.shape == (0, 8, 4)


def test_no_frames_return_the_carried_state():
    triton_scan = _triton_scan_or_skip()
    kw = _cuda(_inputs(2, 0, 8, 4))
    state = torch.randn(2, 8, 4, device="cuda")

    y, h = triton_scan.selective_scan(**kw, state=state)
    _, zeros = triton_scan.selective_scan(**kw)

    assert y.shape == (2, 0, 8)
    assert torch.equal(h, state) and not zeros.any()


def test_more_states_than_the_triton_scan_holds_take_the_torch_scan(
        monkeypatch):
    _triton_scan_or_skip()
    monkeypatch.setattr(scan, "kernel", lambda: None)
    kw = _inputs(2, 9, 5, scan.TRITON_STATES + 1, seed=5)

    y, _ = scan.selective_scan(**_cuda(kw), use_triton=True)

    ref, _ = scan.selective_scan_reference(**kw)
    assert torch.allclose(y.cpu(), ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("batch, carried", [(3, True), (64, False)])
def test_the_scan_runs_on_its_inputs_device_not_the_current_one(batch, carried):
    """Both launches: the fixed tile, and the autotuner on a new shape."""
    triton_scan = _triton_scan_or_skip()
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    kw = _inputs(batch, 77, 29, 16, seed=7)
    state = torch.randn(batch, 29, 16) if carried else None

    with torch.cuda.device(0):
        y, h = triton_scan.selective_scan(**_cuda(kw, "cuda:1"),
                                          state=None if state is None else
                                          state.to("cuda:1"))
        torch.cuda.synchronize(1)

    ref, href = scan.selective_scan_reference(**kw, state=state)
    assert y.device == h.device == torch.device("cuda:1")
    assert torch.allclose(y.cpu(), ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h.cpu(), href, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("carried", [False, True])
def test_the_outputs_stay_float32_under_a_bfloat16_default_dtype(carried):
    triton_scan = _triton_scan_or_skip()
    kw = _cuda(_inputs(2, 31, 37, 16, seed=3))
    state = torch.randn(2, 37, 16, device="cuda") if carried else None
    default = torch.get_default_dtype()

    torch.set_default_dtype(torch.bfloat16)
    try:
        y, h = triton_scan.selective_scan(**kw, state=state)
    finally:
        torch.set_default_dtype(default)

    ref, href = scan.selective_scan_reference(**kw, state=state)
    assert y.dtype == h.dtype == torch.float32
    assert torch.allclose(y, ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h, href, atol=1e-5, rtol=1e-5)


def test_fast_decays_do_not_overflow_in_the_triton_scan():
    triton_scan = _triton_scan_or_skip()
    kw = _cuda(_inputs(1, 50, 4, 2))
    kw["delta"] = kw["delta"] * 100

    y, _ = triton_scan.selective_scan(**kw)

    ref, _ = scan.selective_scan_reference(**kw)
    assert torch.isfinite(y).all()
    assert torch.allclose(y, ref, atol=1e-4, rtol=1e-4)


def _stand_in_kernel(monkeypatch):
    """Makes the CPU pass for a Triton device, with a counting stand-in scan.

    Returns the list that records each call of the stand-in.
    """
    calls = []

    def stand_in(*args, **options):
        calls.append((args[0].shape, dict(options)))
        backwards = options.get("backwards", False)
        if backwards:
            # the frames flipped, scanned and flipped back: six flips
            args = [
                t.flip(1) if i in (0, 1, 3, 4, 6) and t is not None else t
                for i, t in enumerate(args)
            ]
        y, last = scan.selective_scan(*args)
        if backwards:
            y = y.flip(1)
        return (y.to(options.get("out_dtype", torch.float32)),
                last if options.get("keep_last", True) else None)

    monkeypatch.setattr(scan, "triton_available", lambda u, a: True)
    monkeypatch.setattr(scan, "triton_kernel", lambda: stand_in)
    return calls


def _stand_in_compile(monkeypatch):
    """Replaces ``torch.compile`` with a wrapper that records each call."""
    calls = []

    def stand_in(module, **_):

        def compiled(*args, **kwargs):
            calls.append(type(module).__name__)
            return module(*args, **kwargs)

        return compiled

    monkeypatch.setattr(torch, "compile", stand_in)
    return calls


def _stream(vi, x, **opt_in):
    session = vi.stream(**opt_in)
    return torch.cat(
        [session.push(x[:1000]),
         session.push(x[1000:]),
         session.flush()])


def test_a_stream_runs_the_kernels_unless_told_not_to(tiny, monkeypatch):
    monkeypatch.delenv(isolator_lib.FAST_SCAN_ENV, raising=False)
    torch.manual_seed(0)
    x = torch.randn(SR // 10) * 0.3
    expected = _stream(
        isolator_lib.VoiceIsolator(tiny.dual(), device="cpu", mode="streaming"),
        x)
    scans = _stand_in_kernel(monkeypatch)
    attention = []
    monkeypatch.setattr(streaming, "_fused_attention",
                        lambda qkv: attention.append(qkv.shape))
    vi = isolator_lib.VoiceIsolator(tiny.dual(), device="cpu", mode="streaming")

    plain = _stream(vi, x, cuda_kernels=False)
    without = (len(scans), len(attention))
    default = _stream(vi, x)

    assert without == (0, 0)
    assert torch.equal(plain, expected)
    assert scans and attention
    assert all(options == dict(autotune=False,
                               backwards=False,
                               keep_last=True,
                               out_dtype=torch.float32) for _, options in scans)
    assert torch.equal(default, expected)


def test_a_cuda_stream_launches_the_kernels_unless_told_not_to(
        tiny, monkeypatch):
    monkeypatch.delenv(isolator_lib.FAST_SCAN_ENV, raising=False)
    triton_scan = _triton_scan_or_skip()
    attention_kernel = pytest.importorskip(
        "inworld.voice_isolation.cuda.attention_kernel")
    torch.manual_seed(0)
    x = torch.randn(SR // 10) * 0.3
    vi = isolator_lib.VoiceIsolator(tiny.dual(width=64, num_heads=2),
                                    device="cuda",
                                    precision="fp32",
                                    mode="streaming",
                                    block_frames=4,
                                    lookahead_frames=2)
    launches = []
    scanned, attend = triton_scan.selective_scan, attention_kernel.attend
    monkeypatch.setattr(
        triton_scan, "selective_scan",
        lambda *args, **options: launches.append("scan") or scanned(
            *args, **options))
    monkeypatch.setattr(
        attention_kernel, "attend",
        lambda *args: launches.append("attention") or attend(*args))
    default = _stream(vi, x)
    default_launches = set(launches)

    def refuse(name):
        raise AssertionError(f"the plain stream loaded {name}")

    monkeypatch.setattr(cuda, "kernel", refuse)
    plain = _stream(vi, x, cuda_kernels=False)

    assert default_launches == {"scan", "attention"}
    assert torch.allclose(default, plain, atol=1e-5)


@pytest.mark.parametrize("build", ["windowed", "dual"])
def test_optimizing_a_streaming_model_leaves_its_stream_unchanged(
        tiny, monkeypatch, build):
    torch.manual_seed(0)
    x = torch.randn(SR // 10) * 0.3
    vi = isolator_lib.VoiceIsolator(getattr(tiny, build)(),
                                    device="cpu",
                                    mode="streaming")
    before = _stream(vi, x)
    scans = _stand_in_kernel(monkeypatch)
    compiled = _stand_in_compile(monkeypatch)

    fast = vi.optimize_offline(window_batch=4, compile_mode="default")

    after = _stream(vi, x)
    assert fast == (build == "dual")
    assert torch.equal(after, before)
    assert not scans and not compiled


def test_a_dual_model_streams_unchanged_after_an_offline_optimization(
        tiny, monkeypatch):
    torch.manual_seed(0)
    x = torch.randn(SR // 10) * 0.3
    reference = isolator_lib.VoiceIsolator(tiny.dual(),
                                           device="cpu",
                                           mode="streaming")
    expected = _stream(reference, x)
    vi = isolator_lib.VoiceIsolator(tiny.dual(), device="cpu")
    scans = _stand_in_kernel(monkeypatch)
    compiled = _stand_in_compile(monkeypatch)
    assert vi.optimize_offline(window_batch=4, compile_mode="default")
    vi.isolate(x, SR)
    offline_calls = (len(scans), len(compiled))
    scans.clear()
    compiled.clear()

    vi.mode = "streaming"
    streamed = _stream(vi, x, cuda_kernels=False)

    assert all(offline_calls)
    assert torch.equal(streamed, expected)
    assert not scans and not compiled
    vi.mode = "offline"
    vi.isolate(x, SR)
    assert scans and compiled


def test_the_network_keeps_its_default_scan_off_a_gpu_without_a_compiler(
        offline_model, monkeypatch):
    monkeypatch.setattr(c_scan, "library", lambda: None)
    torch.manual_seed(0)
    x = torch.randn(SR // 10) * 0.3
    before = offline_model.enhance(x)

    fast = offline_model.use_fast_scan()

    assert not fast and offline_model.fast_scan == ""
    assert not any(m.fast_scan or m.c_scan
                   for m in offline_model.modules()
                   if isinstance(m, model.Mamba))
    assert torch.equal(offline_model.enhance(x), before)


def test_off_a_gpu_the_triton_scan_is_never_the_one_in_force(offline_model):
    fast = offline_model.use_fast_scan()

    assert offline_model.fast_scan == ("c" if fast else "")
    assert not any(m.fast_scan
                   for m in offline_model.modules()
                   if isinstance(m, model.Mamba))
    assert not offline_model.use_fast_scan(False)
    assert offline_model.fast_scan == ""


def test_the_fast_network_scans_backwards_in_place_and_keeps_no_state(
        offline_model, monkeypatch):
    torch.manual_seed(0)
    x = torch.randn(2, int(0.137 * SR)) * 0.3
    window = dict(chunk_seconds=0.03, overlap_seconds=0.01)
    before = offline_model.enhance(x, **window)
    flips = []
    flip = torch.Tensor.flip
    monkeypatch.setattr(torch.Tensor, "flip",
                        lambda t, *dims: flips.append(1) or flip(t, *dims))
    scans = _stand_in_kernel(monkeypatch)

    assert offline_model.use_fast_scan()
    flips.clear()
    after = offline_model.enhance(x, **window)

    backwards = sum(options["backwards"] for _, options in scans)
    assert scans and backwards * 2 == len(scans)
    # the stand-in flips six times for a backwards scan; the network flips
    # nothing any more
    assert len(flips) == 6 * backwards
    assert not any(options["keep_last"] for _, options in scans)
    torch.testing.assert_close(after, before, rtol=0, atol=1e-5)


def test_the_kept_rates_follow_the_weights(offline_model):
    layer = next(
        m for m in offline_model.modules() if isinstance(m, model.Mamba))
    with torch.no_grad():
        want = -torch.exp(layer.A_log)
        first = layer.rates()
        again = layer.rates()
        layer.A_log.mul_(1.5)
        moved = layer.rates()
    tracked = layer.rates()

    assert again is first and torch.equal(first, want)
    assert torch.equal(moved, -torch.exp(layer.A_log.detach()))
    assert not torch.equal(moved, first)
    assert tracked.requires_grad and not moved.requires_grad


@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("frames", [1, 46, 203])
def test_a_backwards_scan_is_the_flipped_frames_scanned_and_flipped_back(
        gated, frames):
    kernel = _triton_scan_or_skip().selective_scan
    kw = _cuda(_inputs(3, frames, 24, 16))
    if not gated:
        kw["z"] = None
    flipped = {
        k:
            v.flip(1)
            if k in ("u", "delta", "b", "c", "z") and v is not None else v
        for k, v in kw.items()
    }
    want, last = kernel(**flipped, autotune=False)

    got, got_last = kernel(**kw, autotune=False, backwards=True)

    assert torch.equal(got, want.flip(1))
    assert torch.equal(got_last, last)


def test_a_scan_told_to_keeps_no_last_state_and_writes_bfloat16():
    kernel = _triton_scan_or_skip().selective_scan
    kw = _cuda(_inputs(3, 46, 24, 16))
    want, _ = kernel(**kw, autotune=False)

    alone, nothing = kernel(**kw, autotune=False, keep_last=False)
    half, _ = kernel(**kw,
                     autotune=False,
                     keep_last=False,
                     out_dtype=torch.bfloat16)

    assert nothing is None and torch.equal(alone, want)
    assert half.dtype == torch.bfloat16
    assert torch.equal(half, want.to(torch.bfloat16))
    with pytest.raises(ValueError, match="out_dtype"):
        kernel(**kw, out_dtype=torch.float16)


def test_a_compiled_function_takes_the_scan_whole():
    kernel = _triton_scan_or_skip().selective_scan
    if not hasattr(torch.library, "custom_op"):
        pytest.skip("needs torch.library.custom_op (PyTorch 2.4)")
    kw = _cuda(_inputs(3, 46, 24, 16))
    want, _ = kernel(**kw, autotune=False, keep_last=False)

    def scanned(u, delta, a, b, c, d, z):
        y, _ = kernel(u * 1.0,
                      delta,
                      a,
                      b,
                      c,
                      d,
                      z,
                      autotune=False,
                      keep_last=False)
        return y + 0.0

    compiled = torch.compile(scanned, fullgraph=True)
    got = compiled(kw["u"], kw["delta"], kw["a"], kw["b"], kw["c"], kw["d"],
                   kw["z"])

    assert torch.equal(got, want)


def test_the_fast_network_matches_the_default_one_on_a_gpu(offline_model):
    _triton_scan_or_skip()
    offline_model.cuda()
    torch.manual_seed(0)
    x = torch.randn(2, int(0.137 * SR), device="cuda") * 0.3
    before = offline_model.enhance(x, chunk_seconds=0.03, overlap_seconds=0.01)

    fast = offline_model.use_fast_scan()

    y = offline_model.enhance(x, chunk_seconds=0.03, overlap_seconds=0.01)
    assert fast
    assert torch.allclose(y, before, atol=1e-5)
    assert not offline_model.use_fast_scan(enabled=False)


def test_a_gpu_stream_stays_bit_identical_after_an_offline_optimization(tiny):
    """On CUDA with Triton, an offline optimization leaves the stream, on
    its own kernels, as it was."""
    _triton_scan_or_skip()
    torch.manual_seed(0)
    x = torch.randn(SR // 10) * 0.3
    reference = isolator_lib.VoiceIsolator(tiny.dual(),
                                           device="cuda",
                                           mode="streaming")
    expected = _stream(reference, x.cuda())
    vi = isolator_lib.VoiceIsolator(tiny.dual(), device="cuda")

    assert vi.optimize_offline(window_batch=4)
    vi.mode = "streaming"

    assert torch.equal(_stream(vi, x.cuda()), expected)
