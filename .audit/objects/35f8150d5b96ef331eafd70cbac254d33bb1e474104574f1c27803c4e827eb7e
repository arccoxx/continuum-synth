"""Container for the fitted Path-B parameters (plain numpy arrays, saved as .npz + JSON meta)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

import numpy as np

from .fit import NC, NP, PHONES, PIDX

DEFAULT_PATH = Path(__file__).with_name("ljspeech_fit.npz")


@dataclass
class FittedModel:
    cep: Dict[str, np.ndarray]          # spectral-envelope corrections (dim 32)
    voicing: Dict[str, np.ndarray]      # voicing-strength corrections (dim 1)
    duration: Dict[str, np.ndarray]     # log-duration corrections: bias[1,1], phone[NP,1], stress[3,1]
    f0: Dict[str, np.ndarray]           # log-f0 corrections: bias, slope, stress, final, phone
    meta: dict = field(default_factory=dict)

    def duration_scale(self, symbol: str, stress):
        d = self.duration
        v = d["bias"][0, 0] + d["phone"][PIDX[symbol], 0]
        if stress in (0, 1, 2):
            v += d["stress"][stress, 0]
        return float(np.exp(np.clip(v, -0.7, 0.7)))

    def save(self, path=DEFAULT_PATH):
        arrs = {}
        for pre, d in (("cep", self.cep), ("voi", self.voicing), ("dur", self.duration), ("f0", self.f0)):
            for k, v in d.items():
                arrs[f"{pre}__{k}"] = v.astype(np.float32)
        arrs["meta_json"] = np.frombuffer(json.dumps(self.meta, sort_keys=True).encode(), dtype=np.uint8)
        np.savez_compressed(path, **arrs)
        return Path(path)

    @classmethod
    def load(cls, path=DEFAULT_PATH) -> "FittedModel":
        z = np.load(path)
        groups = {"cep": {}, "voi": {}, "dur": {}, "f0": {}}
        for k in z.files:
            if "__" in k:
                a, b = k.split("__", 1)
                groups[a][b] = z[k].astype(np.float64)
        meta = json.loads(bytes(z["meta_json"]).decode())
        return cls(groups["cep"], groups["voi"], groups["dur"], groups["f0"], meta)
