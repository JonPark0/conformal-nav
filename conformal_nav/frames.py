"""Hierarchical complex frames: Global > Complex (line) > Local element.

A frame is a complex affine map  parent = origin + axis * local,
where `axis` carries rotation and scale in one complex number. Changing frame
is one multiply-add, composing frames is multiplying axes, and an analytic
function keeps its form (only a constant factor in derivatives):

    dw/dz_parent = dw/dz_local / axis

Standard frames
  Frame.line(A, B)      : A -> 0, B -> 1   (the "complex" frame of a query)
  Frame.segment(p, q)   : p -> -1, q -> +1 (local frame of a straight element)
  Frame.disk(c, r)      : circle -> unit circle
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Frame:
    origin: complex = 0j
    axis: complex = 1 + 0j
    parent: Optional["Frame"] = None

    # ---------------------------------------------------------- constructors
    @staticmethod
    def line(A, B, parent=None):
        return Frame(complex(A), complex(B) - complex(A), parent)

    @staticmethod
    def segment(p, q, parent=None):
        p, q = complex(p), complex(q)
        return Frame((p + q) / 2, (q - p) / 2, parent)

    @staticmethod
    def disk(c, r, parent=None):
        return Frame(complex(c), complex(r), parent)

    # ---------------------------------------------------------- one level
    def to_local(self, z):
        """parent coordinates -> this frame."""
        return (np.asarray(z) - self.origin) / self.axis

    def to_parent(self, u):
        """this frame -> parent coordinates."""
        return self.origin + self.axis * np.asarray(u)

    # ---------------------------------------------------------- whole chain
    def to_global(self, u):
        z = self.to_parent(u)
        return self.parent.to_global(z) if self.parent else z

    def from_global(self, z):
        if self.parent:
            z = self.parent.from_global(z)
        return self.to_local(z)

    def flatten(self) -> "Frame":
        """Equivalent single frame relative to global."""
        if not self.parent:
            return self
        p = self.parent.flatten()
        return Frame(p.origin + p.axis * self.origin, p.axis * self.axis)

    @property
    def scale(self):
        return abs(self.axis)

    # vectors (velocities, displacements) only rotate/scale, no translation
    def vec_to_parent(self, v):
        return self.axis * np.asarray(v)

    def vec_to_local(self, v):
        return np.asarray(v) / self.axis
