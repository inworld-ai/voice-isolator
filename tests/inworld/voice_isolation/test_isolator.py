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
"""VoiceIsolator on CPU: rates, channels, modes, policies, checkpoints and
precision."""

# pylint: disable=redefined-outer-name
import dataclasses
import json
import os

import numpy as np
import pytest
import torch

from inworld.voice_isolation import audio as audio_lib
from inworld.voice_isolation import c_scan
from inworld.voice_isolation import isolator as isolator_lib
from inworld.voice_isolation import registry


@pytest.fixture
def isolator(dual_model):
    return isolator_lib.VoiceIsolator(dual_model, device="cpu")


def _training_checkpoint(m, path, prefix="isolator.", extra=None):
    """Writes a checkpoint the way training does: config, prefixed state."""
    state = {prefix + k: v for k, v in m.state_dict().items()}
    state.update(extra or {})
    torch.save(
        {
            "config": {
                "modeling": {
                    "compact_family": m.config.to_dict()
                }
            },
            "model": state,
        }, path)
    return str(path)


@pytest.mark.parametrize("sr", [16000, 24000, 44100, 48000])
def test_sample_rate_round_trip(isolator, sr):
    torch.manual_seed(0)
    x = torch.randn(int(0.13 * sr)) * 0.3
    y = isolator.isolate(x, sr)
    assert isinstance(y, torch.Tensor)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_numpy_in_numpy_out_and_output_rate(isolator):
    x = (np.random.RandomState(0).randn(2400) * 0.3).astype(np.float32)
    y = isolator.isolate(x, 24000, output_sample_rate=48000)
    assert isinstance(y, np.ndarray)
    assert y.shape == (4800,)


def test_identity_model_passes_48k_audio_through(identity_model):
    vi = isolator_lib.VoiceIsolator(identity_model, device="cpu")
    torch.manual_seed(0)
    x = torch.randn(4800) * 0.3
    assert torch.equal(vi.isolate(x, 48000), x)
    vi.mode = "streaming"
    assert torch.equal(vi.isolate(x, 48000), x)


def test_the_level_is_left_alone(identity_model):
    vi = isolator_lib.VoiceIsolator(identity_model, device="cpu")
    x = torch.randn(4800) * 0.001
    assert torch.equal(vi.isolate(x, 48000), x)


def test_stereo_and_transposed_inputs_are_downmixed(isolator):
    torch.manual_seed(0)
    mono = torch.randn(4800) * 0.3
    ref = isolator.isolate(mono, 48000)
    assert torch.allclose(isolator.isolate(torch.stack([mono, mono]), 48000),
                          ref,
                          atol=1e-5)
    assert torch.allclose(isolator.isolate(torch.stack([mono, mono], 1), 48000),
                          ref,
                          atol=1e-5)


def test_modes_and_lookahead(isolator):
    assert isolator.mode == "offline" and isolator.lookahead_choices == (0, 2)
    assert isolator.frame_seconds == pytest.approx(16 / 48000)
    torch.manual_seed(0)
    x = torch.randn(4800) * 0.3
    offline = isolator.isolate(x, 48000)
    isolator.mode = "streaming"
    assert isolator.model.lookahead_frames == 0
    k0 = isolator.isolate(x, 48000)
    isolator.lookahead_frames = 2
    assert isolator.model.lookahead_frames == 2
    k2 = isolator.isolate(x, 48000)
    assert not torch.allclose(offline, k0, atol=1e-4)
    assert not torch.allclose(k0, k2, atol=1e-4)
    # the block sets throughput, not latency
    assert isolator.latency_samples() == 64 + 16 * 2
    assert isolator.latency_samples(block_frames=1) == 64 + 16 * 2
    with pytest.raises(ValueError, match="lookahead_frames must be one of"):
        isolator.lookahead_frames = 1
    with pytest.raises(ValueError, match="mode must be one of"):
        isolator.mode = "live"
    isolator.mode = "offline"
    assert torch.equal(isolator.isolate(x, 48000), offline)


def test_an_offline_only_checkpoint_has_no_streaming_mode(offline_model):
    vi = isolator_lib.VoiceIsolator(offline_model, device="cpu")
    assert vi.lookahead_choices == ()
    with pytest.raises(ValueError, match="no streaming mode"):
        vi.mode = "streaming"
    with pytest.raises(ValueError, match="no streaming mode"):
        isolator_lib.VoiceIsolator(offline_model,
                                   device="cpu",
                                   mode="streaming")


def test_the_stream_needs_streaming_mode(isolator):
    with pytest.raises(RuntimeError, match="mode='streaming'"):
        isolator.stream()
    isolator.mode = "streaming"
    stream = isolator.stream(block_frames=2)
    x = torch.randn(2000) * 0.3
    out = torch.cat([stream.push(x), stream.flush()])
    assert out.shape == x.shape


@pytest.mark.parametrize(
    "factory", [isolator_lib.VoiceIsolator, isolator_lib.VoiceIsolator.load])
def test_unsupported_restoration_is_rejected_before_loading(factory):
    with pytest.raises(ValueError,
                       match="Stage-2 restoration is not supported"):
        factory("no-such-checkpoint", stage2="no-such-restorer", device="cpu")


def test_load_accepts_default_stage2_for_frozen_helpers(dual_model, tmp_path):
    path = _training_checkpoint(dual_model, tmp_path / "weights.pt")
    x = torch.randn(4800, generator=torch.Generator().manual_seed(4)) * 0.3
    expected = isolator_lib.VoiceIsolator(dual_model,
                                          device="cpu").isolate(x, 48000)

    loaded = isolator_lib.VoiceIsolator.load(path, stage2=None, device="cpu")
    actual = loaded.isolate(x, 48000)

    assert torch.equal(actual, expected)


def test_the_default_model_is_the_repository_id_resolved_by_mode(
        dual_model, tmp_path, monkeypatch):
    path = _training_checkpoint(dual_model, tmp_path / "weights.pt")
    calls = []

    def resolve(model, mode="offline"):
        calls.append((model, mode))
        return path

    monkeypatch.setattr(registry, "resolve", resolve)

    offline = isolator_lib.VoiceIsolator(device="cpu")
    live = isolator_lib.VoiceIsolator.load(device="cpu", mode="streaming")

    assert calls == [(registry.REPO_ID, "offline"),
                     (registry.REPO_ID, "streaming")]
    assert (offline.mode, live.mode) == ("offline", "streaming")


def test_load_model_reads_safetensors_and_training_checkpoints(
        dual_model, tmp_path):
    # pylint: disable-next=import-outside-toplevel
    import safetensors.torch

    st = {k: v.contiguous() for k, v in dual_model.state_dict().items()}
    safetensors.torch.save_file(
        st,
        str(tmp_path / "m.safetensors"),
        metadata={"config": json.dumps(dual_model.config.to_dict())},
    )
    m1 = isolator_lib.load_model(str(tmp_path / "m.safetensors"))
    m2 = isolator_lib.load_model(
        _training_checkpoint(
            dual_model,
            tmp_path / "ema.pt",
            extra={"isolator.enhance_decoder.heads.0.0.weight": torch.ones(3)}))
    x = torch.randn(3, 2400)
    with torch.inference_mode():
        assert torch.equal(m1(x), dual_model(x))
        assert torch.equal(m2(x), dual_model(x))
    assert m1.config == dual_model.config


def test_a_checkpoint_without_its_architecture_is_refused(dual_model, tmp_path):
    torch.save({"model": dual_model.state_dict()}, tmp_path / "bare.pt")
    with pytest.raises(ValueError, match="no embedded architecture"):
        isolator_lib.load_model(str(tmp_path / "bare.pt"))
    torch.save(dual_model.state_dict(), tmp_path / "state.pt")
    with pytest.raises(ValueError, match="no embedded architecture"):
        isolator_lib.load_model(str(tmp_path / "state.pt"))
    # pylint: disable-next=import-outside-toplevel
    import safetensors.torch

    safetensors.torch.save_file(
        {
            k: v.contiguous() for k, v in dual_model.state_dict().items()
        }, str(tmp_path / "nometa.safetensors"))
    with pytest.raises(ValueError, match="lacks the 'config'"):
        isolator_lib.load_model(str(tmp_path / "nometa.safetensors"))


def test_unknown_config_field_is_rejected(dual_model, tmp_path):
    path = _training_checkpoint(dual_model, tmp_path / "ema.pt")
    raw = torch.load(path, weights_only=True)
    raw["config"]["modeling"]["compact_family"]["future_knob"] = 7
    torch.save(raw, path)
    with pytest.raises(ValueError, match="does not implement"):
        isolator_lib.load_model(path)


def test_save_and_load_audio(tmp_path):
    x = torch.sin(torch.linspace(0, 100, 24000)) * 0.5
    audio_lib.save_audio(str(tmp_path / "a.wav"), x, 24000, subtype="FLOAT")
    y, sr = audio_lib.load_audio(str(tmp_path / "a.wav"))
    assert sr == 24000
    assert torch.allclose(x, y, atol=1e-6)
    assert not os.path.exists(tmp_path / "b.wav")


def test_missing_learned_weights_are_rejected(dual_model, tmp_path):
    """A checkpoint lacking a learned tensor must not run on random init."""
    path = _training_checkpoint(dual_model, tmp_path / "ema.pt")
    raw = torch.load(path, weights_only=True)
    raw["model"].pop("isolator.band_embedding")
    torch.save(raw, path)
    with pytest.raises(RuntimeError, match="missing"):
        isolator_lib.load_model(path)


def test_unexpected_model_weights_are_rejected(dual_model, tmp_path):
    path = _training_checkpoint(
        dual_model,
        tmp_path / "ema.pt",
        extra={"isolator.not_in_this_architecture.weight": torch.zeros(3)})
    with pytest.raises(RuntimeError, match="unexpected"):
        isolator_lib.load_model(path)


class _Payload:
    """Stand-in for an arbitrary pickled object (module scope for pickling)."""


def test_pickled_objects_in_checkpoints_are_refused(tmp_path):
    p = tmp_path / "evil.pt"
    torch.save({"config": {"modeling": {}}, "model": {}, "obj": _Payload()}, p)
    with pytest.raises(ValueError, match="plain tensors"):
        isolator_lib.load_model(str(p))


def _clips(sr, seed=0):
    g = torch.Generator().manual_seed(seed)
    loud = [torch.randn(int(0.05 * sr), generator=g) * 0.2 for _ in range(3)]
    quiet = torch.randn(int(0.03 * sr), generator=g) * 0.05
    return loud + [quiet]


def test_isolate_many_matches_isolate_across_lengths(isolator):
    clips = _clips(isolator.sample_rate)
    single = [isolator.isolate(c, isolator.sample_rate) for c in clips]
    many = isolator.isolate_many(clips, isolator.sample_rate)
    assert len(many) == len(clips)
    for s, m in zip(single, many):
        assert s.shape == m.shape
        assert torch.allclose(s, m, atol=1e-5, rtol=1e-4)


def test_isolate_many_keeps_order_types_and_rates(isolator):
    in_sr = 16000
    clips = [c.numpy() for c in _clips(in_sr, seed=1)]
    out = isolator.isolate_many(clips, in_sr, output_sample_rate=48000)
    assert all(isinstance(o, np.ndarray) for o in out)
    for c, o in zip(clips, out):
        ref = isolator.isolate(c, in_sr, output_sample_rate=48000)
        assert len(o) == len(ref) and np.allclose(o, ref, atol=1e-5, rtol=1e-4)
    same_rate = isolator.isolate_many(clips, in_sr)
    assert [len(o) for o in same_rate] == [len(c) for c in clips]


def test_precision_defaults_to_the_training_precision_on_a_gpu_only(dual_model):
    # auto: bf16 autocast on a CUDA device, float32 anywhere else
    assert isolator_lib.DEFAULT_PRECISION == "auto"
    vi = isolator_lib.VoiceIsolator(dual_model, device="cpu")
    assert vi.precision == "fp32"
    assert isolator_lib.VoiceIsolator(dual_model,
                                      device="cpu",
                                      precision="auto").precision == "fp32"
    assert isolator_lib.VoiceIsolator(dual_model,
                                      device="cpu",
                                      precision="bf16").precision == "bf16"
    if torch.cuda.is_available():
        on_gpu = isolator_lib.VoiceIsolator(dual_model, device="cuda")
        assert on_gpu.precision == "bf16"
    with pytest.raises(ValueError, match="precision"):
        isolator_lib.VoiceIsolator(dual_model, device="cpu", precision="fp8")


def test_reduced_precision_stays_close_to_fp32(tiny):
    if not torch.cuda.is_available():
        pytest.skip("autocast parity is checked on a GPU")
    clip = torch.randn(4800, generator=torch.Generator().manual_seed(2)) * 0.2
    ref = isolator_lib.VoiceIsolator(tiny.dual(),
                                     device="cuda").isolate(clip, 48000)
    for precision in ("fp16", "bf16"):
        out = isolator_lib.VoiceIsolator(tiny.dual(),
                                         device="cuda",
                                         precision=precision).isolate(
                                             clip, 48000)
        err = float(
            (out - ref).pow(2).mean()) / max(float(ref.pow(2).mean()), 1e-12)
        assert err < 1e-4


@pytest.mark.parametrize(
    "kw",
    [
        {
            "chunk_seconds": -1.0
        },
        {
            "overlap_seconds": -0.5
        },
        {
            "chunk_seconds": float("nan")
        },
        {
            "chunk_seconds": 0.0001
        },
    ],
)
def test_invalid_windows_fail_before_any_audio_is_processed(
        isolator, monkeypatch, kw):

    def untouched(*args, **kwargs):
        raise AssertionError("audio was processed")

    monkeypatch.setattr(isolator, "_prepare", untouched)
    with pytest.raises(ValueError):
        isolator.isolate(np.zeros(4800, dtype=np.float32), 48000, **kw)
    with pytest.raises(ValueError):
        isolator.isolate_many([np.zeros(4800, dtype=np.float32)], 48000, **kw)


@pytest.mark.parametrize(
    "audio,message",
    [
        (np.zeros(0, dtype=np.float32), "empty"),
        (np.array([0.1, np.inf, 0.0], dtype=np.float32), "NaN or infinite"),
        (np.array([0.1, np.nan, 0.0], dtype=np.float32), "NaN or infinite"),
    ],
)
def test_empty_or_non_finite_audio_is_refused(isolator, audio, message):
    with pytest.raises(ValueError, match=message):
        isolator.isolate(audio, 48000)


def test_streaming_mode_renders_through_the_stream(isolator):
    torch.manual_seed(0)
    x = torch.randn(2000) * 0.3
    isolator.mode = "streaming"
    isolator.lookahead_frames = 2
    rendered = isolator.isolate(x, 48000)
    session = isolator.stream()
    manual = torch.cat(
        [session.push(x[:900]),
         session.push(x[900:]),
         session.flush()])
    assert torch.allclose(rendered, manual, atol=1e-6)
    assert isolator.block_frames == 4 and isolator.latency_samples(
    ) == 64 + 16 * 2


def test_isolate_many_in_streaming_mode_matches_isolate(isolator):
    isolator.mode = "streaming"
    clips = _clips(isolator.sample_rate)
    single = [isolator.isolate(c, isolator.sample_rate) for c in clips]
    many = isolator.isolate_many(clips, isolator.sample_rate)
    for s, m in zip(single, many):
        assert s.shape == m.shape and torch.allclose(s, m, atol=1e-5)


def test_block_frames_are_validated(dual_model):
    with pytest.raises(ValueError, match="block_frames"):
        isolator_lib.VoiceIsolator(dual_model, device="cpu", block_frames=0)
    vi = isolator_lib.VoiceIsolator(dual_model,
                                    device="cpu",
                                    block_frames=2,
                                    mode="streaming")
    assert vi.latency_samples() == 64 and vi.stream().block_frames == 2


def test_the_streams_memory_is_the_training_window_unless_set(dual_model):
    vi = isolator_lib.VoiceIsolator(dual_model,
                                    device="cpu",
                                    mode="streaming",
                                    lookahead_frames=0)
    assert vi.cache_frames is None
    default = vi.stream()
    longer = isolator_lib.VoiceIsolator(dual_model,
                                        device="cpu",
                                        mode="streaming",
                                        lookahead_frames=0,
                                        cache_frames=2 * default.cache_frames)
    assert longer.stream().cache_frames == 2 * default.cache_frames
    assert longer.stream(cache_frames=7).cache_frames == 7
    with pytest.raises(ValueError, match="cache_frames"):
        isolator_lib.VoiceIsolator(dual_model, device="cpu", cache_frames=0)


def test_the_streams_windows_default_on_and_zero_turns_them_off(dual_model):
    vi = isolator_lib.VoiceIsolator(dual_model,
                                    device="cpu",
                                    mode="streaming",
                                    lookahead_frames=0)
    assert (vi.window_frames,
            vi.crossfade_frames) == (isolator_lib.STREAM_WINDOW_FRAMES,
                                     isolator_lib.STREAM_CROSSFADE_FRAMES)
    session = vi.stream()
    assert (session.window_frames, session.crossfade_frames) == (600, 200)
    assert vi.stream(window_frames=0).window_frames is None
    off = isolator_lib.VoiceIsolator(dual_model,
                                     device="cpu",
                                     mode="streaming",
                                     lookahead_frames=0,
                                     window_frames=0)
    assert off.window_frames is None and off.stream().window_frames is None
    assert off.stream(window_frames=400).crossfade_frames == 200
    custom = isolator_lib.VoiceIsolator(dual_model,
                                        device="cpu",
                                        mode="streaming",
                                        lookahead_frames=0,
                                        window_frames=40,
                                        crossfade_frames=10)
    session = custom.stream()
    assert (session.window_frames, session.crossfade_frames) == (40, 10)
    assert custom.stream(window_frames=80).crossfade_frames == 10
    x = torch.randn(48000, generator=torch.Generator().manual_seed(3)) * 0.3
    y = custom.isolate(x, 48000)
    assert y.shape == x.shape and torch.isfinite(y).all()
    with pytest.raises(ValueError, match="crossfade_frames"):
        isolator_lib.VoiceIsolator(dual_model,
                                   device="cpu",
                                   window_frames=40,
                                   crossfade_frames=40)


def test_offline_passes_run_the_model_over_its_own_output(tiny):
    net = tiny.offline()
    x = torch.randn(4800, generator=torch.Generator().manual_seed(3)) * 0.3
    once = isolator_lib.VoiceIsolator(net, device="cpu", precision="fp32")
    twice = isolator_lib.VoiceIsolator(net,
                                       device="cpu",
                                       precision="fp32",
                                       offline_passes=2)
    assert once.offline_passes == 1 and twice.offline_passes == 2
    with torch.inference_mode():
        expected = net.enhance(net.enhance(x))
    assert torch.allclose(twice.isolate(x, 48000), expected, atol=1e-6)
    assert not torch.allclose(twice.isolate(x, 48000), once.isolate(x, 48000))
    # batched clips take the same passes
    many = twice.isolate_many([x, x[:2400]], 48000)
    assert torch.allclose(many[0], twice.isolate(x, 48000), atol=1e-5)


def test_the_checkpoint_carries_its_passes_and_a_request_overrides_them(tiny):
    net = tiny.dual()
    net.config = dataclasses.replace(net.config, offline_passes=2)
    assert isolator_lib.VoiceIsolator(net, device="cpu").offline_passes == 2
    assert isolator_lib.VoiceIsolator(net, device="cpu",
                                      offline_passes=1).offline_passes == 1
    x = torch.randn(4800, generator=torch.Generator().manual_seed(4)) * 0.3
    # streaming ignores the file's count: the stream is one pass
    live = isolator_lib.VoiceIsolator(net, device="cpu", mode="streaming")
    plain = tiny.dual()
    single = isolator_lib.VoiceIsolator(plain, device="cpu", mode="streaming")
    assert torch.allclose(live.isolate(x, 48000),
                          single.isolate(x, 48000),
                          atol=1e-6)
    # a request above one is refused where it cannot apply
    with pytest.raises(ValueError, match="offline mode"):
        isolator_lib.VoiceIsolator(plain,
                                   device="cpu",
                                   mode="streaming",
                                   offline_passes=2)
    with pytest.raises(ValueError, match="offline mode"):
        isolator_lib.VoiceIsolator(tiny.windowed(),
                                   device="cpu",
                                   mode="streaming",
                                   offline_passes=2)
    with pytest.raises(ValueError, match="whole number"):
        isolator_lib.VoiceIsolator(plain, device="cpu", offline_passes=0)


@pytest.mark.parametrize(
    "cuda,mps,version,fft_ok,expected",
    [
        (True, True, "2.6.0", True, "cuda"),
        (False, True, "2.6.0", True, "mps"),
        (False, True, "2.15.0", True, "mps"),
        (False, False, "2.6.0", True, "cpu"),
        # the supported torch>=2.1 whose MPS backend cannot run the models
        (False, True, "2.1.0", True, "cpu"),
        (False, True, "2.5.1", True, "cpu"),
        # a macOS whose Metal backend lacks a working FFT
        (False, True, "2.6.0", False, "cpu"),
    ])
def test_default_device_prefers_cuda_then_a_working_mps_then_cpu(
        monkeypatch, cuda, mps, version, fft_ok, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    monkeypatch.setattr(torch, "__version__",
                        torch.torch_version.TorchVersion(version))
    monkeypatch.setattr(isolator_lib, "_mps_fft_matches_cpu", lambda: fft_ok)
    assert isolator_lib.default_device() == torch.device(expected)


def test_the_mps_fft_check_reports_a_missing_op_as_unusable(monkeypatch):
    # pylint: disable=protected-access

    def missing(*_):
        raise NotImplementedError("aten::_fft_r2c is not implemented for MPS")

    monkeypatch.setattr(torch.Tensor, "to", lambda self, *_: self)
    monkeypatch.setattr(torch.fft, "rfft", missing)
    isolator_lib._mps_fft_matches_cpu.cache_clear()
    try:
        assert not isolator_lib._mps_fft_matches_cpu()
    finally:
        isolator_lib._mps_fft_matches_cpu.cache_clear()


def test_an_explicit_device_overrides_the_default(dual_model, monkeypatch):
    monkeypatch.setattr(isolator_lib, "default_device",
                        lambda: pytest.fail("default_device was consulted"))
    assert isolator_lib.VoiceIsolator(
        dual_model, device="cpu").device == torch.device("cpu")


@pytest.mark.parametrize("mode", isolator_lib.MODES)
def test_mps_matches_cpu(tiny, mode):
    if isolator_lib.default_device().type != "mps":
        pytest.skip("needs a Metal backend the default would choose")
    clip = torch.randn(9600, generator=torch.Generator().manual_seed(3)) * 0.2
    model = tiny.dual()
    outs = [
        np.asarray(
            isolator_lib.VoiceIsolator(model, device=device,
                                       mode=mode).isolate(clip, 48000))
        for device in ("cpu", "mps")
    ]
    assert outs[1].dtype == outs[0].dtype and outs[1].shape == outs[0].shape
    assert np.allclose(outs[1], outs[0], atol=1e-4)


def test_optimize_offline_without_a_faster_scan_batches_windows_only(
        isolator, monkeypatch):
    monkeypatch.setattr(c_scan, "library", lambda: None)
    torch.manual_seed(0)
    x = torch.randn(int(0.137 * 48000)) * 0.3
    before = isolator.isolate(x,
                              48000,
                              chunk_seconds=0.03,
                              overlap_seconds=0.01)

    fast = isolator.optimize_offline(window_batch=4,
                                     compile_mode="max-autotune-no-cudagraphs")

    y = isolator.isolate(x, 48000, chunk_seconds=0.03, overlap_seconds=0.01)
    assert not fast and isolator.model.fast_scan == ""
    assert isolator.model.window_batch == 4
    assert torch.allclose(y, before, atol=1e-5)
    with pytest.raises(ValueError, match="window_batch"):
        isolator.optimize_offline(window_batch=0)


def test_optimize_offline_on_a_cpu_runs_the_scans_as_c_and_compiles_nothing(
        isolator, monkeypatch):
    if c_scan.library() is None:
        pytest.skip("needs a C compiler")
    compiled = []
    monkeypatch.setattr(torch, "compile",
                        lambda module, **_: compiled.append(module))
    torch.manual_seed(0)
    x = torch.randn(int(0.137 * 48000)) * 0.3
    window = dict(chunk_seconds=0.03, overlap_seconds=0.01)
    before = isolator.isolate(x, 48000, **window)
    isolator.mode = "streaming"
    streamed = isolator.isolate(x, 48000)
    isolator.mode = "offline"
    scans = []
    run = c_scan.selective_scan
    monkeypatch.setattr(c_scan, "selective_scan",
                        lambda *args: scans.append(1) or run(*args))

    fast = isolator.optimize_offline(window_batch=1,
                                     compile_mode="max-autotune-no-cudagraphs")
    after = isolator.isolate(x, 48000, **window)
    offline_scans = len(scans)
    isolator.mode = "streaming"
    streamed_after = isolator.isolate(x, 48000)

    assert fast and isolator.model.fast_scan == "c"
    assert offline_scans and not compiled
    torch.testing.assert_close(after, before, rtol=0, atol=1e-5)
    assert not torch.equal(after, before)
    # a stream keeps the plain recurrence, bit for bit
    assert len(scans) == offline_scans
    assert torch.equal(streamed_after, streamed)


def _fast_forwards(monkeypatch) -> list:
    """Counts the layers' forwards through the fast path."""
    calls = []
    fast = isolator_lib.modeling.Mamba._forward_fast  # pylint: disable=protected-access

    def counted(self, x, backwards):
        calls.append(backwards)
        return fast(self, x, backwards)

    monkeypatch.setattr(isolator_lib.modeling.Mamba, "_forward_fast", counted)
    return calls


def _broken_kernel(monkeypatch, error):

    def broken(self, x, backwards):
        raise error

    monkeypatch.setattr(isolator_lib.modeling.Mamba, "_forward_fast", broken)


WINDOWS = {"chunk_seconds": 0.03, "overlap_seconds": 0.01}


def _clip():
    return torch.randn(int(0.137 * 48000),
                       generator=torch.Generator().manual_seed(0)) * 0.3


def test_a_cpu_keeps_the_default_scan_until_it_is_asked(tiny, monkeypatch):
    monkeypatch.delenv(isolator_lib.FAST_SCAN_ENV, raising=False)

    isolator = isolator_lib.VoiceIsolator(tiny.dual(), device="cpu")

    # a C compiler may be there: nobody asked for its scan
    assert isolator.model.fast_scan == ""


def test_the_triton_scan_is_the_default_where_the_device_has_it(
        tiny, monkeypatch, request, recwarn):
    monkeypatch.delenv(isolator_lib.FAST_SCAN_ENV, raising=False)
    reference = isolator_lib.VoiceIsolator(tiny.dual(), device="cpu").isolate(
        _clip(), 48000, **WINDOWS)
    request.getfixturevalue("triton_here")
    calls = _fast_forwards(monkeypatch)

    isolator = isolator_lib.VoiceIsolator(tiny.dual(), device="cpu")
    chosen = isolator.model.fast_scan
    out = isolator.isolate(_clip(), 48000, **WINDOWS)

    assert chosen == "triton" and calls
    # the kernel ran: nothing fell back
    assert isolator.model.fast_scan == "triton"
    assert not [w for w in recwarn if w.category is RuntimeWarning]
    torch.testing.assert_close(out, reference, rtol=0, atol=1e-5)
    # a streaming position keeps the default scan
    calls.clear()
    isolator.mode = "streaming"
    isolator.isolate(_clip(), 48000)
    assert not calls


def _tuned(isolator) -> set:
    return {
        layer.tuned_lengths
        for layer in isolator.model.modules()
        if isinstance(layer, isolator_lib.modeling.Mamba)
    }


def test_the_kernel_tunes_itself_only_when_optimize_offline_asks(
        tiny, monkeypatch, request):
    monkeypatch.delenv(isolator_lib.FAST_SCAN_ENV, raising=False)
    request.getfixturevalue("triton_here")
    asked = []
    scan = isolator_lib.modeling.scan.selective_scan

    def recorded(*args, **kwargs):
        asked.append((args[0].shape[1], kwargs.get("autotune")))
        return scan(*args, **kwargs)

    monkeypatch.setattr(isolator_lib.modeling.scan, "selective_scan", recorded)
    isolator = isolator_lib.VoiceIsolator(tiny.dual(), device="cpu")
    windows = isolator.model.window_lengths()

    by_default = _tuned(isolator)
    isolator.isolate(_clip(), 48000, **WINDOWS)
    untuned = set(asked)
    isolator.optimize_offline(window_batch=1)
    asked.clear()
    isolator.isolate(_clip(), 48000, **WINDOWS)

    # out of the box no render waits for a benchmark, whatever its length
    assert by_default == {frozenset()}
    assert untuned and not any(tune for _, tune in untuned)
    # asked to optimize, the kernel tunes at the band count and at the
    # checkpoint's own windows, and at no other length: these short windows
    # are none of them
    assert _tuned(isolator) == {windows}
    assert len(isolator.model.edges) in windows
    assert {length for length, tune in asked if tune
           } == ({length for length, _ in asked} & windows)
    assert any(not tune for _, tune in asked)


@pytest.mark.parametrize("how", ["argument", "environment"])
def test_the_default_scan_stays_when_the_fast_one_is_turned_off(
        tiny, monkeypatch, request, how):
    monkeypatch.delenv(isolator_lib.FAST_SCAN_ENV, raising=False)
    reference = isolator_lib.VoiceIsolator(tiny.dual(), device="cpu").isolate(
        _clip(), 48000, **WINDOWS)
    request.getfixturevalue("triton_here")
    calls = _fast_forwards(monkeypatch)
    if how == "environment":
        monkeypatch.setenv(isolator_lib.FAST_SCAN_ENV, "0")

    isolator = isolator_lib.VoiceIsolator(
        tiny.dual(),
        device="cpu",
        fast_scan=False if how == "argument" else None)
    out = isolator.isolate(_clip(), 48000, **WINDOWS)

    assert isolator.model.fast_scan == "" and not calls
    assert torch.equal(out, reference)


def test_the_argument_outranks_the_environment(tiny, monkeypatch, request):
    request.getfixturevalue("triton_here")
    monkeypatch.setenv(isolator_lib.FAST_SCAN_ENV, "0")

    isolator = isolator_lib.VoiceIsolator(tiny.dual(),
                                          device="cpu",
                                          fast_scan=True)

    assert isolator.model.fast_scan == "triton"


def test_the_environment_asks_for_the_fast_scan_on_a_cpu_too(tiny, monkeypatch):
    if c_scan.library() is None:
        pytest.skip("needs a C compiler")
    monkeypatch.setenv(isolator_lib.FAST_SCAN_ENV, "1")

    isolator = isolator_lib.VoiceIsolator(tiny.dual(), device="cpu")

    assert isolator.model.fast_scan == "c"


def test_the_environment_takes_one_or_zero(tiny, monkeypatch):
    monkeypatch.setenv(isolator_lib.FAST_SCAN_ENV, "maybe")

    with pytest.raises(ValueError, match="must be 1 or 0"):
        isolator_lib.VoiceIsolator(tiny.dual(), device="cpu")


def test_a_default_kernel_that_does_not_run_gives_way_to_the_default_scan(
        tiny, monkeypatch, request, recwarn):
    monkeypatch.delenv(isolator_lib.FAST_SCAN_ENV, raising=False)
    reference = isolator_lib.VoiceIsolator(tiny.dual(), device="cpu").isolate(
        _clip(), 48000, **WINDOWS)
    request.getfixturevalue("triton_here")
    _broken_kernel(monkeypatch, RuntimeError("no C compiler"))
    isolator = isolator_lib.VoiceIsolator(tiny.dual(), device="cpu")

    with pytest.warns(RuntimeWarning, match="no C compiler") as caught:
        first = isolator.isolate(_clip(), 48000, **WINDOWS)
    recwarn.clear()
    second = isolator.isolate(_clip(), 48000, **WINDOWS)

    assert len(caught) == 1 and "fast_scan=False" in str(caught[0].message)
    assert torch.equal(first, reference) and torch.equal(second, reference)
    assert isolator.model.fast_scan == ""
    # said once: later renders are quiet
    assert not [w for w in recwarn if w.category is RuntimeWarning]


def test_an_error_that_is_not_the_kernels_is_raised_as_it_is(
        tiny, monkeypatch, request, recwarn):
    monkeypatch.delenv(isolator_lib.FAST_SCAN_ENV, raising=False)
    request.getfixturevalue("triton_here")
    isolator = isolator_lib.VoiceIsolator(tiny.dual(), device="cpu")

    def refused(self, audio, **_):
        raise ValueError("this clip cannot be rendered")

    with monkeypatch.context() as patch:
        patch.setattr(isolator_lib.modeling.VoiceIsolatorNetwork, "enhance",
                      refused)
        with pytest.raises(ValueError, match="cannot be rendered"):
            isolator.isolate(_clip(), 48000, **WINDOWS)

    # nothing was blamed on the kernel, and it is still the one in force
    assert not [w for w in recwarn if w.category is RuntimeWarning]
    assert isolator.model.fast_scan == "triton"
    calls = _fast_forwards(monkeypatch)
    isolator.isolate(_clip(), 48000, **WINDOWS)
    assert calls


def test_running_out_of_gpu_memory_is_not_the_kernels_fault(
        tiny, monkeypatch, request):
    monkeypatch.delenv(isolator_lib.FAST_SCAN_ENV, raising=False)
    request.getfixturevalue("triton_here")
    _broken_kernel(monkeypatch, torch.cuda.OutOfMemoryError("out of memory"))
    isolator = isolator_lib.VoiceIsolator(tiny.dual(), device="cpu")

    with pytest.raises(torch.cuda.OutOfMemoryError):
        isolator.isolate(_clip(), 48000, **WINDOWS)

    assert isolator.model.fast_scan == "triton"


@pytest.mark.parametrize("asked", ["argument", "optimize_offline"])
def test_a_kernel_that_was_asked_for_raises_when_it_does_not_run(
        tiny, monkeypatch, request, asked):
    monkeypatch.delenv(isolator_lib.FAST_SCAN_ENV, raising=False)
    request.getfixturevalue("triton_here")
    _broken_kernel(monkeypatch, RuntimeError("no C compiler"))
    isolator = isolator_lib.VoiceIsolator(
        tiny.dual(),
        device="cpu",
        fast_scan=True if asked == "argument" else None)
    if asked == "optimize_offline":
        isolator.optimize_offline(window_batch=1)

    with pytest.raises(RuntimeError, match="no C compiler"):
        isolator.isolate(_clip(), 48000, **WINDOWS)

    assert isolator.model.fast_scan == "triton"


def test_load_passes_the_choice_of_scan_on(tiny_ckpt, monkeypatch, request):
    monkeypatch.delenv(isolator_lib.FAST_SCAN_ENV, raising=False)
    request.getfixturevalue("triton_here")

    chosen = {
        choice:
            isolator_lib.VoiceIsolator.load(tiny_ckpt,
                                            device="cpu",
                                            fast_scan=choice).model.fast_scan
        for choice in (None, True, False)
    }

    assert chosen == {None: "triton", True: "triton", False: ""}


@pytest.fixture
def vocals_isolator(vocals_model):
    return isolator_lib.VoiceIsolator(vocals_model, device="cpu")


def test_a_checkpoint_with_one_policy_takes_no_other(isolator, dual_model):
    assert isolator.policies == () and isolator.policy is None
    with pytest.raises(ValueError, match="fixed in its weights"):
        isolator.policy = "foreground"
    with pytest.raises(ValueError, match="fixed in its weights"):
        isolator_lib.VoiceIsolator(dual_model, device="cpu", policy="vocals")


def test_the_policy_moves_the_knob_and_the_output(vocals_isolator):
    torch.manual_seed(0)
    x = torch.randn(int(0.13 * 48000)) * 0.3
    assert vocals_isolator.policies == ("foreground", "both", "vocals")
    assert vocals_isolator.policy == "foreground"
    foreground = vocals_isolator.isolate(x, 48000)

    vocals_isolator.policy = "both"
    both = vocals_isolator.isolate(x, 48000)

    assert vocals_isolator.policy == "both"
    assert vocals_isolator.model.voice_policy == "both"
    assert not torch.allclose(both, foreground, atol=1e-4)
    with pytest.raises(ValueError, match="policy must be one of"):
        vocals_isolator.policy = "music"


def test_the_policy_is_set_at_load(vocals_ckpt):
    by_default = isolator_lib.VoiceIsolator.load(vocals_ckpt, device="cpu")
    asked = isolator_lib.VoiceIsolator.load(vocals_ckpt,
                                            device="cpu",
                                            policy="vocals")
    assert by_default.policy == "foreground"
    assert asked.policy == "vocals"
    assert asked.model.num_params == by_default.model.num_params


def test_the_vocals_policy_renders_in_one_pass(vocals_model):
    twice = isolator_lib.VoiceIsolator(vocals_model,
                                       device="cpu",
                                       offline_passes=2)
    twice.policy = "both"
    with pytest.raises(ValueError, match="one pass"):
        twice.policy = "vocals"
    assert twice.policy == "both"


def test_one_pass_at_vocals_holds_however_the_policy_came_in_force(
        vocals_model):
    stereo = torch.zeros(2, 4800)
    vocals_model.set_policy("vocals")

    with pytest.raises(ValueError, match="one pass"):
        isolator_lib.VoiceIsolator(vocals_model, device="cpu", offline_passes=2)
    once = isolator_lib.VoiceIsolator(vocals_model, device="cpu")
    once.offline_passes = 2

    with pytest.raises(ValueError, match="one pass"):
        once.isolate(stereo, 48000)
    with pytest.raises(ValueError, match="one pass"):
        once.separate(stereo, 48000)
    with pytest.raises(ValueError, match="one pass"):
        once.isolate_many([stereo], 48000)


def test_speech_policies_downmix_and_the_vocals_policy_keeps_stereo(
        vocals_isolator):
    torch.manual_seed(0)
    stereo = torch.randn(2, int(0.13 * 48000)) * 0.3
    downmixed = vocals_isolator.isolate(stereo, 48000)
    assert downmixed.shape == stereo.shape[-1:]
    assert torch.equal(downmixed,
                       vocals_isolator.isolate(stereo.mean(0), 48000))

    vocals_isolator.policy = "vocals"
    kept = vocals_isolator.isolate(stereo, 48000)
    alone = vocals_isolator.isolate(stereo[0], 48000)

    assert kept.shape == stereo.shape
    assert alone.shape == stereo.shape[-1:]
    assert not torch.allclose(kept[0], alone, atol=1e-4)
    with torch.inference_mode():
        direct = vocals_isolator.model(stereo[None])[0]
    assert torch.equal(kept, direct)


def test_stereo_comes_back_in_the_layout_and_type_it_came_in(vocals_isolator):
    stereo = (np.random.RandomState(0).randn(2, 2400) * 0.3).astype(np.float32)
    vocals_isolator.policy = "vocals"
    first = vocals_isolator.isolate(stereo, 24000)

    last = vocals_isolator.isolate(stereo.T, 24000)
    resampled = vocals_isolator.isolate(stereo.T,
                                        24000,
                                        output_sample_rate=48000)
    six = vocals_isolator.isolate(np.repeat(stereo, 3, axis=0), 24000)

    assert isinstance(first, np.ndarray) and first.shape == (2, 2400)
    assert last.shape == (2400, 2)
    assert np.array_equal(last, first.T)
    assert resampled.shape == (4800, 2)
    assert six.shape == (2400,)


def test_separate_at_a_speech_policy_gives_the_background(vocals_isolator):
    torch.manual_seed(0)
    x = torch.randn(int(0.13 * 48000)) * 0.3

    voice, background = vocals_isolator.separate(x, 48000)

    assert torch.equal(voice, vocals_isolator.isolate(x, 48000))
    assert torch.equal(background, x - voice)


@pytest.mark.parametrize("rate, output_rate", [(44100, None), (96000, None),
                                               (44100, 48000), (48000, 16000)])
def test_the_voice_and_the_background_add_up_to_the_input_at_the_output_rate(
        vocals_isolator, rate, output_rate):
    torch.manual_seed(0)
    x = torch.randn(int(0.13 * rate)) * 0.3

    voice, background = vocals_isolator.separate(x,
                                                 rate,
                                                 output_sample_rate=output_rate)

    out = output_rate or rate
    aligned = audio_lib.fit_length(audio_lib.resample(x, rate, out),
                                   voice.shape[-1])
    assert torch.equal(
        voice, vocals_isolator.isolate(x, rate, output_sample_rate=output_rate))
    assert voice.shape == background.shape
    assert float(background.abs().max()) > 1e-3
    torch.testing.assert_close(voice + background, aligned, rtol=0, atol=1e-6)


def test_the_background_of_stereo_is_its_downmix_less_the_voice(
        vocals_isolator):
    stereo = (np.random.RandomState(0).randn(2117, 2) * 0.3).astype(np.float32)

    voice, background = vocals_isolator.separate(stereo, 44100)

    assert isinstance(background, np.ndarray)
    assert voice.shape == background.shape == (2117,)
    np.testing.assert_allclose(voice + background, stereo.mean(1), atol=1e-6)


def test_separate_at_the_vocals_policy_gives_the_accompaniment(vocals_isolator):
    torch.manual_seed(0)
    stereo = torch.randn(2, int(0.137 * 48000)) * 0.3
    window = dict(chunk_seconds=0.03, overlap_seconds=0.01)
    vocals_isolator.policy = "vocals"

    vocals, accompaniment = vocals_isolator.separate(stereo, 48000, **window)

    assert vocals.shape == accompaniment.shape == stereo.shape
    assert torch.equal(vocals, vocals_isolator.isolate(stereo, 48000, **window))
    want = vocals_isolator.model.separate(stereo[None], **window)[1][0]
    assert torch.equal(accompaniment, want)
    assert not torch.allclose(accompaniment, stereo - vocals, atol=1e-4)


def test_separate_is_an_offline_render(isolator):
    isolator.mode = "streaming"
    with pytest.raises(RuntimeError, match="mode='offline'"):
        isolator.separate(torch.zeros(4800), 48000)


def test_isolate_many_groups_mono_and_stereo_clips_apart(vocals_isolator):
    torch.manual_seed(0)
    n = int(0.11 * 48000)
    clips = [
        torch.randn(2, n) * 0.3,
        torch.randn(n) * 0.3,
        torch.randn(2, n) * 0.3,
        torch.randn(n, 2) * 0.3,
    ]
    vocals_isolator.policy = "vocals"

    many = vocals_isolator.isolate_many(clips, 48000)

    for clip, got in zip(clips, many):
        assert got.shape == clip.shape
        assert torch.allclose(got,
                              vocals_isolator.isolate(clip, 48000),
                              atol=1e-5)


def test_optimize_streaming_asks_for_graphs_then_for_kernels(isolator):
    isolator.mode = "streaming"
    torch.manual_seed(0)
    x = torch.randn(int(0.2 * 48000)) * 0.1
    plain = isolator.isolate(x, 48000)
    asked = []
    stream = isolator.stream

    def recorded(**options):
        asked.append((options.get("cuda_graphs",
                                  False), options.get("cuda_kernels", False)))
        return stream(**options)

    isolator.stream = recorded

    isolator.optimize_streaming()
    optimized = isolator.isolate(x, 48000)

    # on the CPU no stream can be graphed, and the kernels are the default
    # code, so the output is the default stream's
    assert asked == [(True, False), (False, True)]
    assert torch.equal(optimized, plain)


def test_isolate_streams_as_a_live_session_does(isolator):
    isolator.mode = "streaming"
    asked = []
    stream = isolator.stream

    def recorded(**options):
        asked.append(options)
        return stream(**options)

    isolator.stream = recorded

    isolator.isolate(torch.zeros(4800), 48000)

    # the session decides whether it runs the kernels, as a live one does
    assert asked == [dict(lengths=None, cuda_kernels=None)]


def _stream_kernels(monkeypatch, error=None):
    """Makes the CPU pass for a GPU that has the stream's kernels: the plain
    scan stands in for the kernel, or ``error`` is raised by every launch.

    Returns the list that records each launch.
    """
    scan = isolator_lib.modeling.scan
    launches = []

    def kernel(*args, **options):
        launches.append(options)
        if error is not None:
            raise error
        return scan.selective_scan(*args)

    monkeypatch.setattr(scan, "triton_available", lambda u, a: True)
    monkeypatch.setattr(scan, "triton_kernel", lambda: kernel)
    return launches


def _live(model, **options):
    return isolator_lib.VoiceIsolator(model,
                                      device="cpu",
                                      mode="streaming",
                                      **options)


def _streamed(isolator, **options):
    session = isolator.stream(**options)
    return session, torch.cat([session.push(_clip()), session.flush()])


def test_a_live_stream_runs_the_kernels_where_the_gpu_has_them(
        tiny, monkeypatch, recwarn):
    monkeypatch.delenv(isolator_lib.FAST_SCAN_ENV, raising=False)
    _, reference = _streamed(_live(tiny.dual()), block_frames=3)
    launches = _stream_kernels(monkeypatch)
    isolator = _live(tiny.dual())
    tried = []
    run = isolator._stream_kernels_run  # pylint: disable=protected-access
    monkeypatch.setattr(isolator, "_stream_kernels_run",
                        lambda: tried.append(1) or run())

    session, streamed = _streamed(isolator, block_frames=3)
    launched = len(launches)
    isolated = isolator.isolate(_clip(), 48000)
    _streamed(isolator)

    assert session.cuda_kernels and launched
    assert torch.equal(streamed, reference)
    # isolate() streams a file as a live session streams audio
    assert len(launches) > launched
    torch.testing.assert_close(isolated, reference, rtol=0, atol=1e-5)
    # tried once, before the first session, and it ran: nothing said
    assert tried == [1]
    assert not [w for w in recwarn if w.category is RuntimeWarning]


def test_trying_the_stream_kernels_runs_every_kind_of_block_a_stream_can(
        tiny, monkeypatch):
    monkeypatch.delenv(isolator_lib.FAST_SCAN_ENV, raising=False)
    _stream_kernels(monkeypatch)
    isolator = _live(tiny.dual())
    sizes = []
    run = isolator_lib.streaming.Stream._run_block  # pylint: disable=protected-access

    def recorded(self, spectra):
        sizes.append((self.cuda_kernels, spectra.shape[0]))
        return run(self, spectra)

    monkeypatch.setattr(isolator_lib.streaming.Stream, "_run_block", recorded)

    isolator.stream(block_frames=4)

    # 16 frames, one and two: the scan compiles a variant for a multiple of
    # 16, for one frame and for any other count, and a later session may use
    # bigger blocks than this one
    assert sizes[:3] == [(True, 16), (True, 1), (True, 2)]


@pytest.mark.parametrize("how", ["argument", "environment", "session"])
def test_a_stream_keeps_its_default_code_when_the_kernels_are_turned_off(
        tiny, monkeypatch, how):
    monkeypatch.delenv(isolator_lib.FAST_SCAN_ENV, raising=False)
    _, reference = _streamed(_live(tiny.dual()))
    launches = _stream_kernels(monkeypatch)
    if how == "environment":
        monkeypatch.setenv(isolator_lib.FAST_SCAN_ENV, "0")
    isolator = _live(tiny.dual(),
                     fast_scan=False if how == "argument" else None)
    options = {"cuda_kernels": False} if how == "session" else {}

    session, streamed = _streamed(isolator, **options)

    assert not session.cuda_kernels and not launches
    assert torch.equal(streamed, reference)


def test_stream_kernels_that_do_not_run_give_way_to_the_default_code(
        tiny, monkeypatch, recwarn):
    monkeypatch.delenv(isolator_lib.FAST_SCAN_ENV, raising=False)
    _, reference = _streamed(_live(tiny.dual()))
    _stream_kernels(monkeypatch, RuntimeError("no C compiler"))
    isolator = _live(tiny.dual())

    with pytest.warns(RuntimeWarning, match="no C compiler") as caught:
        session, first = _streamed(isolator)
    recwarn.clear()
    second = isolator.isolate(_clip(), 48000)

    assert len(caught) == 1 and "fast_scan=False" in str(caught[0].message)
    assert not session.cuda_kernels
    assert torch.equal(first, reference)
    torch.testing.assert_close(second, reference, rtol=0, atol=1e-5)
    # said once: later streams are quiet
    assert not [w for w in recwarn if w.category is RuntimeWarning]


def test_a_stream_error_that_is_not_the_kernels_is_raised_as_it_is(
        tiny, monkeypatch, recwarn):
    monkeypatch.delenv(isolator_lib.FAST_SCAN_ENV, raising=False)
    launches = _stream_kernels(monkeypatch)
    isolator = _live(tiny.dual())

    def refused(self, audio):
        raise ValueError("this stream cannot run")

    with monkeypatch.context() as patch:
        patch.setattr(isolator_lib.streaming.Stream, "push", refused)
        with pytest.raises(ValueError, match="cannot run"):
            isolator.stream()

    # nothing was blamed on the kernels: the next session tries them again
    assert not [w for w in recwarn if w.category is RuntimeWarning]
    session, _ = _streamed(isolator)
    assert session.cuda_kernels and launches


@pytest.mark.parametrize("error, options", [
    (torch.cuda.OutOfMemoryError("out of memory"), {}),
    (RuntimeError("no C compiler"), {
        "cuda_kernels": True
    }),
])
def test_stream_kernels_raise_when_asked_for_or_out_of_memory(
        tiny, monkeypatch, recwarn, error, options):
    monkeypatch.delenv(isolator_lib.FAST_SCAN_ENV, raising=False)
    _stream_kernels(monkeypatch, error)

    with pytest.raises(type(error), match=str(error)):
        _streamed(_live(tiny.dual()), **options)

    assert not [w for w in recwarn if w.category is RuntimeWarning]
