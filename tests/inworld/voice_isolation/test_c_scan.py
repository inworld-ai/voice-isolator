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
"""The compiled C scan: the plain recurrence's numbers, where it builds."""

# pylint: disable=protected-access,redefined-outer-name

import os
import pathlib

import pytest
import torch

from inworld.voice_isolation import c_scan
from inworld.voice_isolation import scan


@pytest.fixture
def fresh(monkeypatch, tmp_path):
    """The module as a new process has it, with a cache folder of its own."""
    monkeypatch.setattr(c_scan, "_STATE", {})
    monkeypatch.setenv("VOICE_ISOLATION_CACHE", str(tmp_path / "cache"))
    return tmp_path / "cache"


@pytest.fixture
def built(fresh):
    """The built library's cache folder; skips where there is no compiler."""
    if c_scan.library() is None:
        pytest.skip("needs a C compiler")
    return fresh


def _scan(rows, frames, channels, states, seed=0):
    g = torch.Generator().manual_seed(seed)
    return dict(u=torch.randn(rows, frames, channels, generator=g),
                delta=torch.nn.functional.softplus(
                    torch.randn(rows, frames, channels, generator=g)),
                a=-torch.exp(torch.randn(channels, states, generator=g)),
                b=torch.randn(rows, frames, states, generator=g),
                c=torch.randn(rows, frames, states, generator=g),
                d=torch.randn(channels, generator=g),
                z=torch.randn(rows, frames, channels, generator=g),
                state=torch.randn(rows, channels, states, generator=g))


@pytest.mark.usefixtures("built")
@pytest.mark.parametrize("shape", [(2, 9, 8, 16), (3, 37, 13, 5), (1, 1, 1, 1),
                                   (5, 4, 40, 16), (7, 3, 9, 2)])
@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("carried", [False, True])
def test_it_gives_the_plain_recurrence_s_output_and_state(
        shape, gated, carried, monkeypatch):
    args = _scan(*shape)
    if not gated:
        args["z"] = None
    if not carried:
        args["state"] = None
    want, want_state = scan.selective_scan_reference(**args)
    ran = []
    compiled = c_scan.selective_scan
    monkeypatch.setattr(c_scan, "selective_scan",
                        lambda *a: ran.append(1) or compiled(*a))

    got, state = scan.selective_scan(**args, use_c=True)
    scan.selective_scan(**args)

    assert len(ran) == 1
    assert got.dtype == state.dtype == torch.float32
    assert got.shape == want.shape and state.shape == want_state.shape
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(state, want_state, rtol=1e-5, atol=1e-5)


@pytest.mark.usefixtures("built")
def test_the_threads_share_the_work_and_change_nothing(monkeypatch):
    monkeypatch.setattr(c_scan, "THREAD_WORK", 64)
    args = _scan(6, 11, 21, 16)
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        alone = c_scan.selective_scan(**args)
        torch.set_num_threads(5)
        shared = c_scan.selective_scan(**args)
        torch.set_num_threads(3)
        again = c_scan.selective_scan(**args)
    finally:
        torch.set_num_threads(before)

    assert torch.equal(alone[0], shared[0]) and torch.equal(alone[1], shared[1])
    assert torch.equal(alone[0], again[0])
    assert c_scan._STATE["pool_owner"][0] == 3


@pytest.mark.usefixtures("built")
def test_a_small_scan_starts_no_thread():
    args = _scan(2, 4, 16, 16)
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        c_scan.selective_scan(**args)
    finally:
        torch.set_num_threads(before)

    assert "pool" not in c_scan._STATE


@pytest.mark.usefixtures("built")
def test_strided_and_bfloat16_inputs_are_read_as_their_float32_copies():
    args = _scan(3, 8, 16, 16)
    want = c_scan.selective_scan(**args)[0]
    strided = dict(args)
    strided["u"] = torch.stack((args["u"], args["u"] * 0), -1)[..., 0]
    assert not strided["u"].is_contiguous()
    half = dict(args)
    half["u"] = args["u"].bfloat16()
    rounded = dict(args)
    rounded["u"] = half["u"].float()

    got = c_scan.selective_scan(**strided)[0]
    lossy = c_scan.selective_scan(**half)[0]

    assert torch.equal(got, want)
    assert torch.equal(lossy, c_scan.selective_scan(**rounded)[0])
    assert not torch.equal(lossy, want)


@pytest.mark.usefixtures("built")
def test_a_scan_tracked_for_a_gradient_keeps_the_plain_recurrence():
    args = _scan(2, 5, 8, 16)
    args["u"].requires_grad_()

    tracked, _ = scan.selective_scan(**args, use_c=True)
    with torch.no_grad():
        untracked, _ = scan.selective_scan(**args, use_c=True)

    assert tracked.requires_grad and not untracked.requires_grad
    assert torch.equal(tracked.detach(), scan.selective_scan(**args)[0])
    assert not torch.equal(untracked, tracked.detach())


@pytest.mark.usefixtures("built")
def test_more_states_than_a_tile_holds_keep_the_plain_recurrence():
    args = _scan(2, 5, 8, c_scan.STATES + 1)

    assert not c_scan.available(args["u"], args["a"])
    assert torch.equal(
        scan.selective_scan(**args, use_c=True)[0],
        scan.selective_scan(**args)[0])


def test_without_a_compiler_every_scan_runs_as_before(fresh, monkeypatch):
    monkeypatch.setattr(c_scan, "_compiler", lambda: None)
    args = _scan(2, 5, 8, 16)

    assert c_scan.library() is None
    assert not c_scan.available(args["u"], args["a"])
    assert torch.equal(
        scan.selective_scan(**args, use_c=True)[0],
        scan.selective_scan(**args)[0])
    assert not fresh.exists() or not list(fresh.iterdir())


def test_a_compiler_that_fails_leaves_no_library(fresh, monkeypatch, tmp_path):
    failing = tmp_path / "cc"
    failing.write_text("#!/bin/sh\nexit 1\n")
    failing.chmod(0o755)
    monkeypatch.setenv("CC", str(failing))

    assert c_scan.library() is None
    assert not list(fresh.glob("*.so"))


def test_the_library_is_built_once_and_found_again(built, monkeypatch):
    (first,) = built.glob("scan-*.so")
    stamp = first.stat().st_mtime_ns
    monkeypatch.setattr(c_scan, "_STATE", {})
    monkeypatch.setattr(c_scan, "_build", lambda *args: False)

    again = c_scan.library()

    assert again is not None
    assert [p.name for p in built.iterdir()] == [first.name]
    assert first.stat().st_mtime_ns == stamp


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="needs POSIX ownership")
def test_a_cache_folder_others_can_write_is_not_loaded_from(built, monkeypatch):
    built.chmod(0o777)
    monkeypatch.setattr(c_scan, "_STATE", {})

    library = c_scan.library()

    assert c_scan._cache_folder() is None
    assert library is not None
    private = pathlib.Path(c_scan._STATE["scratch"].name)
    assert private != built and list(private.glob("scan-*.so"))
    assert private.stat().st_mode & 0o077 == 0


@pytest.mark.usefixtures("built")
def test_a_forked_process_gets_threads_of_its_own(monkeypatch):
    monkeypatch.setattr(c_scan, "THREAD_WORK", 64)
    args = _scan(4, 6, 16, 16)
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        want = c_scan.selective_scan(**args)[0]
        pool = c_scan._STATE["pool"]
        monkeypatch.setattr(os, "getpid", lambda: -1)
        got = c_scan.selective_scan(**args)[0]
    finally:
        torch.set_num_threads(before)

    assert c_scan._STATE["pool"] is not pool
    assert torch.equal(got, want)
