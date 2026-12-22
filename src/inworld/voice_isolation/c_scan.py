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
"""The selective scan as compiled C, for CPUs.

The CPU counterpart of the Metal and Triton kernels: each task keeps the
state of eight of one row's channels on the stack and walks the frames, where
the plain recurrence prepares every frame's factors for every channel and
state in memory first. On a CPU the scans are most of an offline render, and
this one runs them several times faster.

It is opt-in (``VoiceIsolatorNetwork.use_fast_scan``, which
``VoiceIsolator.optimize_offline`` calls): the C source below is compiled
with the system's C compiler the first time it is asked for, into the user's
cache directory (``VOICE_ISOLATION_CACHE``, else ``inworld-voice-isolation``
under ``XDG_CACHE_HOME`` or ``~/.cache``), and loaded with ``ctypes``. Where
there is no compiler, or the build fails, ``library`` returns None and every
scan runs as before.
Its exponentials are a polynomial accurate to about one part in ten million,
so the output differs from the default scan's by float32 rounding, as the
other kernels' does.

Threads come from Python, ``torch.get_num_threads()`` of them, each running a
share of the tasks with the interpreter lock released: no OpenMP, so nothing
is linked but the C library.
"""

import concurrent.futures
import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile

import torch

# states a channel's tile holds, and channels a tile holds: sixteen values
# fill two AVX2 registers or one of AVX-512's
STATES = 16
TILE = 8
LOG2_E = 1.4426950408889634
# a thread is worth starting for at least this many channel frames (a few
# milliseconds of scanning): a stream's few frames run on the caller's own
THREAD_WORK = 1 << 16
_SOURCE = r"""
#include <math.h>
#include <stdint.h>
#include <string.h>

#define STATES 16
#define TILE 8

/* 2^x as a degree-5 polynomial of the fraction of x, relative error about
   1.5e-7; written so that a compiler vectorises it over sixteen values. */
static inline void exp2_sixteen(const float *restrict in,
                                float *restrict out) {
  for (int n = 0; n < STATES; ++n) {
    float x = in[n];
    x = x < -126.0f ? -126.0f : (x > 127.0f ? 127.0f : x);
    float whole = floorf(x);
    float part = x - whole;
    float p = 1.8775767e-3f;
    p = p * part + 8.9893397e-3f;
    p = p * part + 5.5826318e-2f;
    p = p * part + 2.4015361e-1f;
    p = p * part + 6.9315308e-1f;
    p = p * part + 1.0f;
    int32_t bits = ((int32_t)whole + 127) << 23;
    float scale;
    memcpy(&scale, &bits, sizeof(scale));
    out[n] = p * scale;
  }
}

/* u, delta, z, y: [rows, frames, channels]; b, c: [rows, frames, states];
   rate: [channels, STATES], the decay rates times log2(e), zero beyond the
   model's states; skip: [channels]; carried, last: [rows, channels, STATES].
   All float32 and contiguous; z and carried may be null. A task is one
   row's tile of TILE channels; tasks [first, stop) are run. */
void selective_scan(const float *restrict u, const float *restrict delta,
                    const float *restrict rate, const float *restrict b,
                    const float *restrict c, const float *restrict skip,
                    const float *restrict z, const float *restrict carried,
                    float *restrict y, float *restrict last, int64_t frames,
                    int64_t channels, int64_t states, int64_t first,
                    int64_t stop) {
  const float log2e = 1.4426950408889634f;
  const int64_t tiles = (channels + TILE - 1) / TILE;
  for (int64_t task = first; task < stop; ++task) {
    const int64_t row = task / tiles;
    const int64_t from = (task % tiles) * TILE;
    const int64_t count = from + TILE <= channels ? TILE : channels - from;
    float h[TILE][STATES];
    for (int64_t k = 0; k < count; ++k)
      for (int n = 0; n < STATES; ++n)
        h[k][n] = carried ? carried[(row * channels + from + k) * STATES + n]
                          : 0.0f;
    for (int64_t t = 0; t < frames; ++t) {
      const int64_t at = (row * frames + t) * channels + from;
      const float *restrict b_t = b + (row * frames + t) * states;
      const float *restrict c_t = c + (row * frames + t) * states;
      float in_t[STATES] = {0}, out_t[STATES] = {0};
      float outs[STATES] = {0}, gates[STATES] = {0}, opened[STATES];
      for (int64_t n = 0; n < states; ++n) {
        in_t[n] = b_t[n];
        out_t[n] = c_t[n];
      }
      for (int64_t k = 0; k < count; ++k) {
        const float *restrict r = rate + (from + k) * STATES;
        const float step = delta[at + k];
        const float x = u[at + k];
        const float drive = step * x;
        float power[STATES], decay[STATES];
        for (int n = 0; n < STATES; ++n) power[n] = step * r[n];
        exp2_sixteen(power, decay);
        float out = 0.0f;
        for (int n = 0; n < STATES; ++n) {
          const float hn = decay[n] * h[k][n] + drive * in_t[n];
          h[k][n] = hn;
          out += hn * out_t[n];
        }
        outs[k] = out + x * skip[from + k];
      }
      if (z) {
        for (int64_t k = 0; k < count; ++k) gates[k] = -z[at + k] * log2e;
        exp2_sixteen(gates, opened);
        for (int64_t k = 0; k < count; ++k)
          outs[k] *= z[at + k] / (1.0f + opened[k]);
      }
      for (int64_t k = 0; k < count; ++k) y[at + k] = outs[k];
    }
    for (int64_t k = 0; k < count; ++k)
      for (int n = 0; n < STATES; ++n)
        last[(row * channels + from + k) * STATES + n] = h[k][n];
  }
}
"""
# without errno and traps the compiler may vectorise floorf and the sums as
# written; nothing here reorders the arithmetic (no -ffast-math)
_FLAGS = ("-O3", "-fPIC", "-shared", "-fno-math-errno", "-fno-trapping-math")
# tried first: the build is for this machine's processor, and is kept under
# a name that says which
_NATIVE = "-march=native"
_STATE: dict = {}


def _compiler() -> str | None:
    """The C compiler to build with: ``CC``, else cc, gcc or clang."""
    for name in (os.environ.get("CC"), "cc", "gcc", "clang"):
        if name and shutil.which(name):
            return shutil.which(name)
    return None


def _processor() -> str:
    """What tells this machine's processor from another's that shares the
    cache directory: its architecture and, on Linux, its feature flags."""
    described = platform.machine()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith(("flags", "Features")):
                    return described + line
    except OSError:
        pass
    return described + platform.processor()


def _cache_folder() -> str | None:
    """The user's cache folder for the built library, made if missing; None
    where it cannot be made or is not this user's alone to write: a library
    is loaded only from a folder nobody else could have put one in."""
    folder = os.environ.get("VOICE_ISOLATION_CACHE") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.join(
            os.path.expanduser("~"), ".cache"), "inworld-voice-isolation")
    try:
        os.makedirs(folder, mode=0o700, exist_ok=True)
        status = os.stat(folder)
    except OSError:
        return None
    if hasattr(os, "getuid") and (status.st_uid != os.getuid() or
                                  status.st_mode & 0o022):
        return None
    return folder


def _private_folder() -> str:
    """A folder of this process's own, removed when the process ends."""
    if "scratch" not in _STATE:
        # pylint: disable-next=consider-using-with
        _STATE["scratch"] = tempfile.TemporaryDirectory(
            prefix="voice-isolation-")
    return _STATE["scratch"].name


def _build(compiler: str, flags: tuple, path: str) -> bool:
    """Compiles the source to ``path``, written whole or not at all."""
    folder = os.path.dirname(path)
    try:
        with tempfile.TemporaryDirectory(dir=folder) as scratch:
            source = os.path.join(scratch, "scan.c")
            built = os.path.join(scratch, "scan.so")
            with open(source, "w", encoding="utf-8") as fh:
                fh.write(_SOURCE)
            done = subprocess.run(
                [compiler, *flags, source, "-o", built, "-lm"],
                capture_output=True,
                check=False,
                timeout=120)
            if done.returncode != 0 or not os.path.isfile(built):
                return False
            os.replace(built, path)
    except (OSError, subprocess.SubprocessError):
        return False
    return True


def _load(path: str):
    try:
        loaded = ctypes.CDLL(path)
    except OSError:
        return None
    pointer = ctypes.POINTER(ctypes.c_float)
    loaded.selective_scan.argtypes = [pointer] * 10 + [ctypes.c_int64] * 5
    loaded.selective_scan.restype = None
    return loaded


def library():
    """The compiled scan, built on first use and kept; None where it cannot
    be built or loaded (no C compiler, a read-only machine)."""
    if "library" in _STATE:
        return _STATE["library"]
    _STATE["library"] = None
    compiler = _compiler()
    if compiler is None:
        return None
    folder = _cache_folder() or _private_folder()
    for flags in ((*_FLAGS, _NATIVE), _FLAGS):
        key = hashlib.sha256("\n".join(
            (_SOURCE, compiler, *flags, _processor())).encode()).hexdigest()
        path = os.path.join(folder, f"scan-{key[:20]}.so")
        if os.path.isfile(path) or _build(compiler, flags, path):
            loaded = _load(path)
            if loaded is not None:
                _STATE["library"] = loaded
                return loaded
    return None


def available(u: torch.Tensor, a: torch.Tensor) -> bool:
    """Whether the compiled scan runs a scan over ``u`` with rates ``a``: a
    CPU scan of at most ``STATES`` states, where the library builds."""
    return (u.device.type == "cpu" and a.shape[-1] <= STATES and
            library() is not None)


def _pool(threads: int) -> concurrent.futures.ThreadPoolExecutor:
    """The threads the tasks are shared between, kept between scans; made
    again for another count, and in a forked process, which has none of its
    parent's threads."""
    owner = (threads, os.getpid())
    if _STATE.get("pool_owner") != owner:
        if "pool" in _STATE and _STATE["pool_owner"][1] == os.getpid():
            _STATE["pool"].shutdown(wait=False)
        _STATE["pool"] = concurrent.futures.ThreadPoolExecutor(
            threads, thread_name_prefix="voice-isolation-scan")
        _STATE["pool_owner"] = owner
    return _STATE["pool"]


def _pointer(tensor: torch.Tensor | None):
    if tensor is None:
        return ctypes.POINTER(ctypes.c_float)()
    return ctypes.cast(tensor.data_ptr(), ctypes.POINTER(ctypes.c_float))


def selective_scan(
    u: torch.Tensor,
    delta: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
    z: torch.Tensor | None = None,
    state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``scan.selective_scan`` on CPU tensors, as compiled C.

    The arguments and the results are those of ``scan.selective_scan``; the
    caller checks ``available`` first. Nothing is tracked for autograd.
    """
    rows, frames, channels = u.shape
    states = a.shape[-1]
    with torch.no_grad():
        u, delta, b, c = (t.float().contiguous() for t in (u, delta, b, c))
        rate = u.new_zeros(channels, STATES)
        rate[:, :states] = a.float() * LOG2_E
        skip = d.float().contiguous()
        gate = None if z is None else z.float().contiguous()
        carried = None
        if state is not None:
            carried = u.new_zeros(rows, channels, STATES)
            carried[..., :states] = state.float()
        y = u.new_empty(rows, frames, channels)
        last = u.new_zeros(rows, channels, STATES)
        tasks = rows * -(-channels // TILE)
        if tasks and frames:
            run = library().selective_scan
            arguments = (*map(
                _pointer, (u, delta, rate, b, c, skip, gate, carried, y, last)),
                         frames, channels, states)
            threads = max(
                1,
                min(torch.get_num_threads(), tasks,
                    rows * frames * channels // THREAD_WORK))
            if threads == 1:
                run(*arguments, 0, tasks)
            else:
                edges = [tasks * i // threads for i in range(threads + 1)]
                shares = [
                    _pool(threads).submit(run, *arguments, first, stop)
                    for first, stop in zip(edges, edges[1:])
                ]
                for share in shares:
                    share.result()
        elif carried is not None:
            last = carried
    return y, last[..., :states].contiguous()
