"""Data model for a long-wave radiation column.

A column has ``n_layers`` physical layers numbered from the surface upwards;
layer ``j`` lies between interface ``j`` (below) and interface ``j + 1``
(above).  For every band a delivered layer provides an upward and a downward
transmittance, an upward and a downward independent source term, and a heat
capacity.

The medium acts affinely on the incident flux::

    F_up[j + 1] = t_up[j] * F_up[j] + s_up[j]
    F_dn[j]     = t_dn[j] * F_dn[j + 1] + s_dn[j]

The top boundary fixes ``F_dn[n_layers]``; the surface fixes::

    F_up[0] = bottom_emission + reflectance * F_dn[0]

A layer with ``heat_capacity == 0`` is a delivered zero-thickness
transparent layer: its interface fluxes are physical but it has no heating
rate.  A layer that has not arrived is represented by ``None`` in
:class:`ColumnState.layers` and has no physical meaning yet.  The two are
never conflated.

All numbers are float64.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

__all__ = [
    "BandSpec",
    "LayerData",
    "ColumnSpec",
    "ColumnState",
    "RadiationError",
    "OpaqueError",
    "InputError",
]


class RadiationError(ValueError):
    """Base class for invalid radiation input."""


class OpaqueError(RadiationError):
    """Structural error: unknown band, out-of-range layer, bad shape."""


class InputError(RadiationError):
    """A delivered number is outside its physical domain."""


def _finite(name: str, value: float) -> float:
    v = float(value)
    if not math.isfinite(v):
        raise InputError(f"{name} must be finite, got {value!r}")
    return v


@dataclass(frozen=True)
class BandSpec:
    """Name and spectral weight of one band.

    A weight of exactly zero means the band does not contribute to any
    heating rate, although its fluxes are still solved for diagnostics.
    """

    name: str
    weight: float

    def __post_init__(self) -> None:
        w = float(self.weight)
        if not math.isfinite(w) or w < 0.0:
            raise InputError(
                f"band {self.name!r}: weight must be finite and non-negative"
            )


@dataclass(frozen=True)
class LayerData:
    """Delivered optics of one layer in one band."""

    t_up: float
    t_dn: float
    s_up: float
    s_dn: float
    heat_capacity: float

    def __post_init__(self) -> None:
        for name in ("t_up", "t_dn", "s_up", "s_dn", "heat_capacity"):
            _finite(name, getattr(self, name))
        for name in ("t_up", "t_dn"):
            t = float(getattr(self, name))
            if t < 0.0 or t > 1.0:
                raise InputError(f"{name} must lie in [0, 1], got {t!r}")
        if float(self.heat_capacity) < 0.0:
            raise InputError(
                f"heat_capacity must be non-negative, got {self.heat_capacity!r}"
            )

    @property
    def is_zero_thickness(self) -> bool:
        return float(self.heat_capacity) == 0.0

    @property
    def is_opaque_up(self) -> bool:
        return float(self.t_up) == 0.0

    @property
    def is_opaque_dn(self) -> bool:
        return float(self.t_dn) == 0.0

    def as_tuple(self) -> tuple:
        return (
            float(self.t_up),
            float(self.t_dn),
            float(self.s_up),
            float(self.s_dn),
            float(self.heat_capacity),
        )


@dataclass(frozen=True)
class ColumnSpec:
    """Static identity, geometry and boundary data of one column.

    ``band_specs`` fixes the band order used to index ``top``,
    ``bottom_emission`` and ``reflectance``.
    """

    name: str
    n_layers: int
    band_specs: Sequence[BandSpec]
    top: Sequence[float]
    bottom_emission: Sequence[float]
    reflectance: Sequence[float]

    def __post_init__(self) -> None:
        n = int(self.n_layers)
        if n < 0:
            raise OpaqueError(f"column {self.name!r}: n_layers must be non-negative")
        names = [b.name for b in self.band_specs]
        if not names:
            raise OpaqueError(f"column {self.name!r}: at least one band is required")
        if len(set(names)) != len(names):
            raise OpaqueError(f"column {self.name!r}: duplicate band names")
        for label, arr in (
            ("top", self.top),
            ("bottom_emission", self.bottom_emission),
            ("reflectance", self.reflectance),
        ):
            if len(arr) != len(names):
                raise OpaqueError(
                    f"column {self.name!r}: {label} must have one entry per band"
                )
            for value in arr:
                _finite(label, value)
        for rho in self.reflectance:
            r = float(rho)
            if r < 0.0 or r > 1.0:
                raise InputError(
                    f"column {self.name!r}: reflectance must lie in [0, 1]"
                )

    @property
    def bands(self) -> List[str]:
        return [b.name for b in self.band_specs]

    def band_index(self, band: str) -> int:
        for i, b in enumerate(self.band_specs):
            if b.name == band:
                return i
        raise OpaqueError(f"column {self.name!r}: unknown band {band!r}")

    def weight(self, band: str) -> float:
        return float(self.band_specs[self.band_index(band)].weight)

    def top_of(self, band: str) -> float:
        return float(self.top[self.band_index(band)])

    def emission_of(self, band: str) -> float:
        return float(self.bottom_emission[self.band_index(band)])

    def reflectance_of(self, band: str) -> float:
        return float(self.reflectance[self.band_index(band)])


@dataclass
class ColumnState:
    """Mutable assembly state of one column.

    ``layers[j][band]`` is a :class:`LayerData` once that layer/band has
    arrived, otherwise ``None``.  Insertion order of ``band_specs`` is
    preserved.
    """

    spec: ColumnSpec
    layers: List[Dict[str, Optional[LayerData]]] = field(default_factory=list)

    def __post_init__(self) -> None:
        n = self.spec.n_layers
        if not self.layers:
            self.layers = [{b: None for b in self.spec.bands} for _ in range(n)]
        elif len(self.layers) != n:
            raise OpaqueError(
                f"column {self.spec.name!r}: layers must have exactly {n} entries"
            )
        for j, row in enumerate(self.layers):
            for band in self.spec.bands:
                row.setdefault(band, None)

    def delivered_mask(self, band: str) -> np.ndarray:
        self.spec.band_index(band)
        return np.array(
            [self.layers[j][band] is not None for j in range(self.spec.n_layers)],
            dtype=bool,
        )

    def is_delivered(self, layer: int, band: str) -> bool:
        return self.layers[layer][band] is not None

    def set_layer(
        self, layer: int, band: str, data: Optional[LayerData]
    ) -> None:
        self.spec.band_index(band)
        if not (0 <= layer < self.spec.n_layers):
            raise OpaqueError(
                f"column {self.spec.name!r}: layer index {layer} out of range"
            )
        self.layers[layer][band] = data

    def get_layer(self, layer: int, band: str) -> LayerData:
        self.spec.band_index(band)
        data = self.layers[layer][band]
        if data is None:
            raise OpaqueError(
                f"column {self.spec.name!r} band {band!r}: "
                f"layer {layer} has not arrived"
            )
        return data

    def clone(self) -> "ColumnState":
        return ColumnState(
            spec=self.spec,
            layers=[
                {band: data for band, data in row.items()} for row in self.layers
            ],
        )
