"""Letters as 'subatomic particles', words as 'atoms'.

A letter particle is a feature vector:
  [8 code bits | charge | mass | spin | vowel | ascender | descender | x-height | case]
The 8 code bits (latin-1) make the particle -> letter map exactly invertible, so a
word-atom built from particles decodes back to the identical string (lossless).
  charge : +1 vowel (nucleus-forming), -1 consonant, 0 other
  mass   : English letter-frequency rank, normalised (common letters are 'light')
  spin   : +1/2 voiced consonant or vowel, -1/2 voiceless consonant
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

FREQ_ORDER = "etaoinshrdlcumwfgypbvkjxqz"
VOWELS = set("aeiou")
VOICED = set("bdgjlmnrvwyz") | VOWELS
ASCENDERS = set("bdfhklt")
DESCENDERS = set("gjpqy")
PARTICLE_DIM = 16


@dataclass(frozen=True)
class Particle:
    char: str
    vector: tuple

    @property
    def charge(self) -> float:
        return self.vector[8]

    @property
    def mass(self) -> float:
        return self.vector[9]

    @property
    def spin(self) -> float:
        return self.vector[10]

    def array(self) -> np.ndarray:
        return np.array(self.vector, dtype=np.float64)


def particle(ch: str) -> Particle:
    if len(ch) != 1:
        raise ValueError("one character")
    code = ord(ch)
    if code > 255:
        raise ValueError("particles cover latin-1 (code points 0..255)")
    bits = [(code >> i) & 1 for i in range(8)]
    lo = ch.lower()
    alpha = lo in FREQ_ORDER
    charge = 1.0 if lo in VOWELS else (-1.0 if alpha else 0.0)
    mass = (FREQ_ORDER.index(lo) + 1) / 26.0 if alpha else 0.0
    spin = (0.5 if lo in VOICED else -0.5) if alpha else 0.0
    vec = bits + [charge, mass, spin, float(lo in VOWELS), float(lo in ASCENDERS),
                  float(lo in DESCENDERS), float(alpha and lo not in ASCENDERS | DESCENDERS),
                  float(ch.isupper())]
    return Particle(ch, tuple(float(v) for v in vec))


def decode_particle(vector) -> str:
    v = np.asarray(vector, dtype=np.float64)
    code = int(sum(int(round(v[i])) << i for i in range(8)))
    return chr(code)


@dataclass
class Atom:
    """A word: an ordered bound state of letter particles."""
    particles: List[Particle]

    @classmethod
    def from_word(cls, word: str) -> "Atom":
        return cls([particle(c) for c in word])

    @classmethod
    def from_vectors(cls, vectors) -> "Atom":
        return cls.from_word("".join(decode_particle(v) for v in vectors))

    @property
    def word(self) -> str:
        return "".join(p.char for p in self.particles)

    def matrix(self) -> np.ndarray:
        return np.array([p.vector for p in self.particles], dtype=np.float64).reshape(-1, PARTICLE_DIM)

    @property
    def nucleus(self) -> List[int]:
        """Indices of vowel particles (the nucleus)."""
        return [i for i, p in enumerate(self.particles) if p.charge > 0]

    @property
    def mass(self) -> float:
        return float(sum(p.mass for p in self.particles))

    @property
    def charge(self) -> float:
        return float(sum(p.charge for p in self.particles))

    @property
    def spin(self) -> float:
        return float(sum(p.spin for p in self.particles))

    def vector(self) -> np.ndarray:
        """Order-aware fixed-size summary: sum of particles + linearly position-weighted sum
        (a 'dipole moment', so anagrams like stop/pots get distinct vectors)."""
        m = self.matrix()
        if not len(m):
            return np.zeros(2 * PARTICLE_DIM)
        pos = ((np.arange(len(m)) + 0.5) / len(m))[:, None]
        return np.concatenate([m.sum(0), (m * pos).sum(0)])
