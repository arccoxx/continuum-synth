"""Array backend abstraction: CuPy (CUDA) -> torch CUDA -> numpy fallback.

Select with get_backend("auto"|"cupy"|"torch"|"numpy") or env CONTINUUM_BACKEND.
The CuPy path also compiles a real CUDA kernel (CUDA_ADDITIVE_KERNEL): one thread
per output sample summing an oscillator bank with float64 phase, the hot loop of
additive/time synthesis. On machines without a GPU everything runs on numpy with
the same maths, and the tests compare backends against the numpy reference.
"""
from __future__ import annotations

import os
from typing import List

import numpy as np

CUDA_ADDITIVE_KERNEL = r"""
extern "C" __global__
void additive_bank(const double* freq, const double* amp, const double* phase0,
                   const int n_voices, const double inv_sr, const long long start,
                   const long long n, float* out)
{
    long long t = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= n) return;
    double ts = (double)(start + t) * inv_sr;
    double acc = 0.0;
    for (int v = 0; v < n_voices; ++v) {
        double ph = phase0[v] + freq[v] * ts;
        ph -= floor(ph);                      // keep phase in [0,1) for precision
        acc += amp[v] * sinpi(2.0 * ph);
    }
    out[t] = (float)acc;
}
"""


def _cupy_ok() -> bool:
    try:
        import cupy  # noqa: F401
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _torch_cuda_ok() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def available_backends() -> List[str]:
    out = []
    if _cupy_ok():
        out.append("cupy")
    if _torch_cuda_ok():
        out.append("torch")
    out.append("numpy")
    return out


class Backend:
    """Small uniform API over numpy / cupy / torch."""

    def __init__(self, name: str):
        self.name = name
        self._kernel = None
        if name == "numpy":
            self.xp = np
            self.is_gpu = False
        elif name == "cupy":
            import cupy
            self.xp = cupy
            self.is_gpu = True
        elif name == "torch":
            import torch
            self.xp = torch
            self.device = torch.device("cuda")
            self.is_gpu = True
        else:
            raise ValueError(f"unknown backend {name}")

    def __repr__(self) -> str:
        return f"Backend({self.name}, gpu={self.is_gpu})"

    # --- array helpers ---------------------------------------------------
    def asarray(self, a, dtype="float64"):
        if self.name == "torch":
            import torch
            return torch.as_tensor(np.asarray(a), dtype=getattr(torch, dtype), device=self.device)
        return self.xp.asarray(a, dtype=dtype)

    def arange(self, n):
        if self.name == "torch":
            import torch
            return torch.arange(n, dtype=torch.float64, device=self.device)
        return self.xp.arange(n, dtype="float64")

    def to_numpy(self, a) -> np.ndarray:
        if self.name == "numpy":
            return np.asarray(a)
        if self.name == "cupy":
            return self.xp.asnumpy(a)
        return a.detach().cpu().numpy()

    def sin2pi(self, phase):
        return self.xp.sin(2.0 * np.pi * phase)

    def frac(self, x):
        return x - self.xp.floor(x)

    # --- synthesis primitives ---------------------------------------------
    def additive_bank(self, freqs, amps, phases, n: int, sample_rate: int, start: int = 0) -> np.ndarray:
        """Sum of sines: out[t] = sum_v a_v sin(2pi(phi_v + f_v (start+t)/sr)). Returns numpy float32."""
        freqs = np.asarray(freqs, np.float64)
        amps = np.asarray(amps, np.float64)
        phases = np.asarray(phases, np.float64)
        if self.name == "cupy":
            cp = self.xp
            if self._kernel is None:
                self._kernel = cp.RawKernel(CUDA_ADDITIVE_KERNEL, "additive_bank")
            out = cp.empty(n, dtype=cp.float32)
            threads = 256
            blocks = (n + threads - 1) // threads
            self._kernel((blocks,), (threads,),
                         (cp.asarray(freqs), cp.asarray(amps), cp.asarray(phases), np.int32(freqs.size),
                          np.float64(1.0 / sample_rate), np.int64(start), np.int64(n), out))
            return cp.asnumpy(out)
        t = (start + self.arange(n)) / sample_rate
        f, a, p = self.asarray(freqs), self.asarray(amps), self.asarray(phases)
        out = self.xp.zeros(n, dtype=self.xp.float64) if self.name != "torch" else self.xp.zeros(n, dtype=self.xp.float64, device=self.device)
        chunk = 64  # bound memory: voices processed in chunks
        for i in range(0, freqs.size, chunk):
            ph = self.frac(p[i:i + chunk, None] + f[i:i + chunk, None] * t[None, :])
            out = out + (a[i:i + chunk, None] * self.sin2pi(ph)).sum(0)
        return self.to_numpy(out).astype(np.float32)


def get_backend(preferred: str = "auto") -> Backend:
    preferred = os.environ.get("CONTINUUM_BACKEND", preferred).lower()
    avail = available_backends()
    if preferred == "auto":
        return Backend(avail[0])
    if preferred not in avail:
        return Backend("numpy")  # graceful fallback
    return Backend(preferred)


def additive_bank_reference(freqs, amps, phases, n, sample_rate, start=0) -> np.ndarray:
    """Plain-loop reference used by tests to validate every backend."""
    t = (start + np.arange(n)) / sample_rate
    out = np.zeros(n)
    for f, a, p in zip(freqs, amps, phases):
        out += a * np.sin(2 * np.pi * (p + f * t))
    return out
