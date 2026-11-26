"""Linear-time forward assembly of segmented long-wave columns.

For every band of every column the solver performs exactly one downward
scan from the top boundary and one upward scan from the surface.  All
interface fluxes of all bands therefore cost ``O(n_layers * n_bands)``.
No dense matrix, no full-spectrum/full-layer quadratic expansion and no
per-interface rescan of the column is used.

Recurrences (band ``b``, layer ``j``, interfaces ``0..n`` from the surface)::

    Fdn[n]   = top
    Fdn[j]   = t_dn[j] * Fdn[j+1] + s_dn[j]
    Fup[0]   = bottom_emission + reflectance * Fdn[0]
    Fup[j+1] = t_up[j] * Fup[j] + s_up[j]
    H[j]     = sum_b w_b * (Fup[j] + Fdn[j+1] - Fup[j+1] - Fdn[j]) / C[j]

Partial delivery
----------------
A layer that has *not arrived* is ``None``: its interfaces are undetermined
and no heating rate through it can be released.  A delivered layer with
``heat_capacity == 0`` is a zero-thickness transparent layer: its interface
fluxes are physical and released, but it has no heating rate.

An exact zero transmittance is an opaque barrier in that direction.  It
re-seeds the flux on the near side from the source alone, so the near-side
window can be released even when layers on the far side have not arrived.
The *other* direction keeps its own undetermined state.  A barrier never
turns an undetermined heating rate into a determined one: heating needs
both directions at both interfaces of the layer.

Every deferred interface/layer is recorded in a ledger with its column,
band, direction, interface/layer and the exact missing layers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

from .model import ColumnState, OpaqueError

__all__ = [
    "BandResult",
    "ColumnResult",
    "BatchResult",
    "solve_column",
    "solve_batch",
    "diff_columns",
    "check_tolerances",
    "GAP",
    "SURFACE",
    "UNKNOWN",
    "KNOWN",
    "PENDING",
    "ZERO_THICKNESS",
]

#: An interface flux is undetermined because layers in the listed gap are absent.
GAP = "missing_layers"
#: An upward interface flux needs the downward flux at the surface, which
#: needs the downward window to reach the surface through nonzero reflectance.
SURFACE = "surface_down"
#: Fallback tag (never expected with well-formed input).
UNKNOWN = "unknown"

#: Heating rate is released.
KNOWN = "known"
#: Heating rate is deferred.
PENDING = "pending"
#: Layer arrived with zero heat capacity: no heating rate exists.
ZERO_THICKNESS = "zero_thickness"


@dataclass
class BandResult:
    """Forward result of one band of one column.

    ``f_up``/``f_dn`` have length ``n_layers + 1``; entries whose
    ``*_known`` mask is false are ``nan``.  ``heating_band`` is this band's
    contribution to the heating rate, already multiplied by the band
    weight.  ``up_origin``/``down_origin`` point at the blocker (missing
    layer gap or surface reflection) for each undetermined interface.
    """

    band: str
    weight: float
    f_up: np.ndarray
    f_dn: np.ndarray
    up_known: np.ndarray
    dn_known: np.ndarray
    heating_band: np.ndarray
    heating_band_known: np.ndarray
    pending_flux: List[dict] = field(default_factory=list)
    up_origin: List[Optional[Tuple]] = field(default_factory=list)
    down_origin: List[Optional[Tuple]] = field(default_factory=list)

    def origin(self, direction: str, interface: int) -> Optional[Tuple]:
        if direction == "up":
            return self.up_origin[interface]
        if direction == "down":
            return self.down_origin[interface]
        raise OpaqueError(f"unknown direction {direction!r}")

    def blocker_dict(self, direction: str, interface: int) -> dict:
        """Describe what blocks the ``direction`` flux at ``interface``.

        A missing-layer gap is reported as a compact inclusive range so
        that a large gap shared by many interfaces does not cost a full
        layer list per interface.
        """
        origin = self.origin(direction, interface)
        if origin is None:
            return {"kind": UNKNOWN}
        if origin[0] == GAP:
            lo, hi = int(origin[1]), int(origin[2])
            return {
                "kind": GAP,
                "layer_start": lo,
                "layer_stop": hi,
                "n_missing": hi - lo + 1,
            }
        return {"kind": SURFACE, "interface": 0}

    def pending_for(
        self, direction: str, interface: int, quantity: str = "flux"
    ) -> dict:
        detail = {
            "band": self.band,
            "direction": direction,
            "interface": int(interface),
            "quantity": quantity,
        }
        detail.update(self.blocker_dict(direction, interface))
        return detail

@dataclass
class ColumnResult:
    """Forward result of one column at one revision."""

    column: str
    n_layers: int
    bands: Dict[str, BandResult]
    heating: np.ndarray
    heating_known: np.ndarray
    heating_status: List[str]
    heating_pending: List[dict] = field(default_factory=list)
    revision: Optional[int] = None

    def interface(self, band: str, direction: str) -> np.ndarray:
        b = self.bands[band]
        return b.f_up if direction == "up" else b.f_dn

    def is_flux_known(self, band: str, direction: str, interface: int) -> bool:
        b = self.bands[band]
        mask = b.up_known if direction == "up" else b.dn_known
        return bool(mask[interface])

    def flux_pending(self) -> List[dict]:
        out: List[dict] = []
        for b in self.bands.values():
            out.extend(dict(p) for p in b.pending_flux)
        return out

    def reconcile(self, band: str) -> List[dict]:
        """Pair up-and-down fluxes at every physical interface of ``band``.

        Both directions at one interface index refer to the same physical
        boundary, so the two values must be compared there and nowhere
        else.  Each entry reports the two values with their own
        availability, which distinguishes a known zero from a deferred
        flux.
        """
        br = self.bands[band]
        out: List[dict] = []
        for j in range(self.n_layers + 1):
            out.append(
                {
                    "interface": j,
                    "up": float(br.f_up[j]) if br.up_known[j] else None,
                    "down": float(br.f_dn[j]) if br.dn_known[j] else None,
                    "up_known": bool(br.up_known[j]),
                    "down_known": bool(br.dn_known[j]),
                }
            )
        return out

    def energy_budget(self, band: str) -> Optional[float]:
        """Net energy absorbed by the column in ``band``, if determinate.

        Summing the per-layer net input telescopes to
        ``weight * (Fdn[n] - Fup[n] + Fup[0] - Fdn[0])``: downward flux in
        and upward flux out at the top, upward surface emission in and
        downward flux into the surface out.  All four boundary values must
        be known; a plausible boundary budget is no substitute for the
        per-layer heating rates, which is why they are reported separately.
        """
        br = self.bands[band]
        n = self.n_layers
        if not (br.dn_known[n] and br.up_known[n] and br.up_known[0]
                and br.dn_known[0]):
            return None
        return float(br.weight) * (
            float(br.f_dn[n])
            - float(br.f_up[n])
            + float(br.f_up[0])
            - float(br.f_dn[0])
        )

    def pending(self) -> List[dict]:
        """All deferred output, each localised by band/direction/layer."""
        out = self.flux_pending()
        out.extend(dict(p) for p in self.heating_pending)
        return out

    def summary(self) -> dict:
        return {
            "column": self.column,
            "revision": self.revision,
            "n_layers": self.n_layers,
            "flux": {
                band: {
                    "up": b.f_up.tolist(),
                    "down": b.f_dn.tolist(),
                    "up_known": b.up_known.tolist(),
                    "down_known": b.dn_known.tolist(),
                }
                for band, b in self.bands.items()
            },
            "heating": self.heating.tolist(),
            "heating_known": self.heating_known.tolist(),
            "heating_status": list(self.heating_status),
            "budget": {
                band: self.energy_budget(band) for band in self.bands
            },
            "pending": self.pending(),
        }


@dataclass
class BatchResult:
    """Results of a batch of columns, keyed by column name."""

    columns: Dict[str, ColumnResult]
    revision: Optional[int] = None

    def __getitem__(self, name: str) -> ColumnResult:
        return self.columns[name]

    def pending(self) -> List[dict]:
        out: List[dict] = []
        for col in self.columns.values():
            for item in col.pending():
                out.append({"column": col.column, **item})
        return out

    def summary(self) -> dict:
        return {
            "revision": self.revision,
            "columns": {c: r.summary() for c, r in self.columns.items()},
            "pending": self.pending(),
        }


def _sweep_down(
    state: ColumnState, band: str, top: float
) -> Tuple[np.ndarray, np.ndarray, List[Optional[Tuple]], List[dict]]:
    """One downward pass.  Gap bookkeeping is O(number of layers).

    Scanning downwards, a missing layer blocks itself and every interface
    below it, but nothing above it.  Undetermined interfaces therefore
    group by the single gap that lies above them.
    """
    n = state.spec.n_layers
    f = np.full(n + 1, np.nan, dtype=np.float64)
    known = np.zeros(n + 1, dtype=bool)
    origin: List[Optional[Tuple]] = [None] * (n + 1)

    f[n] = float(top)
    known[n] = True

    blocked: List[int] = []
    missing: List[int] = []
    groups: List[Tuple[List[int], List[int]]] = []

    def seal() -> None:
        if blocked:
            groups.append((blocked[:], missing[:]))
            blocked.clear()
            missing.clear()

    for j in range(n - 1, -1, -1):
        layer = state.layers[j][band]
        if layer is None:
            missing.append(j)
            blocked.append(j)
            known[j] = False
            continue
        if known[j + 1]:
            f[j] = float(layer.t_dn) * f[j + 1] + float(layer.s_dn)
            known[j] = True
            seal()
        elif float(layer.t_dn) == 0.0:
            # Exact zero transmittance: the downward flux just below the
            # barrier is fixed by the layer source, independent of the
            # undetermined flux above it.
            f[j] = float(layer.s_dn)
            known[j] = True
            seal()
        else:
            blocked.append(j)
            known[j] = False
    seal()

    pending: List[dict] = []
    for interfaces, gap_layers in groups:
        interfaces.sort()
        gap_layers.sort()
        span = (gap_layers[0], gap_layers[-1])
        for j in interfaces:
            origin[j] = (GAP, span[0], span[1])
        pending.append(
            {
                "band": band,
                "direction": "down",
                "quantity": "flux",
                "kind": GAP,
                "layer_start": span[0],
                "layer_stop": span[1],
                "n_missing": len(gap_layers),
                "interfaces": interfaces,
            }
        )
    pending.sort(key=lambda item: item["interfaces"][0])
    return f, known, origin, pending


def _sweep_up(
    state: ColumnState,
    band: str,
    f_dn: np.ndarray,
    dn_known: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, List[Optional[Tuple]], List[dict]]:
    """One upward pass, including the surface reflection coupling.

    Scanning upwards, a missing layer blocks itself and every interface
    above it, but nothing below it.
    """
    spec = state.spec
    n = spec.n_layers
    f = np.full(n + 1, np.nan, dtype=np.float64)
    known = np.zeros(n + 1, dtype=bool)
    origin: List[Optional[Tuple]] = [None] * (n + 1)

    emission = spec.emission_of(band)
    rho = spec.reflectance_of(band)

    blocked: List[int] = []
    missing: List[int] = []
    includes_surface = False
    groups: List[Tuple[List[int], List[int], bool]] = []

    def seal() -> None:
        nonlocal includes_surface
        if blocked:
            groups.append((blocked[:], missing[:], includes_surface))
            blocked.clear()
            missing.clear()
            includes_surface = False

    if rho == 0.0:
        # Zero reflectance: the emitted surface flux is final without any
        # downward flux reaching the surface.
        f[0] = emission
        known[0] = True
    elif dn_known[0]:
        f[0] = emission + rho * f_dn[0]
        known[0] = True
    else:
        known[0] = False
        blocked.append(0)
        includes_surface = True

    for j in range(n):
        layer = state.layers[j][band]
        if layer is None:
            missing.append(j)
            blocked.append(j + 1)
            known[j + 1] = False
            continue
        if known[j]:
            f[j + 1] = float(layer.t_up) * f[j] + float(layer.s_up)
            known[j + 1] = True
            seal()
        elif float(layer.t_up) == 0.0:
            # Upward barrier: the flux above it is fixed by the source even
            # while the incident flux below it is still undetermined.
            f[j + 1] = float(layer.s_up)
            known[j + 1] = True
            seal()
        else:
            blocked.append(j + 1)
            known[j + 1] = False
    seal()

    pending: List[dict] = []
    for interfaces, gap_layers, surface in groups:
        interfaces.sort()
        gap_layers.sort()
        detail: dict = {
            "band": band,
            "direction": "up",
            "quantity": "flux",
        }
        if surface:
            # Interface 0 is blocked by the surface reflection; any missing
            # layers above it are additional requirements.  When no layer is
            # missing the whole run is blocked by the surface reflection.
            if gap_layers:
                span = (gap_layers[0], gap_layers[-1])
                for j in interfaces:
                    origin[j] = (SURFACE,) if j == 0 else (GAP, span[0], span[1])
                detail["layer_start"] = span[0]
                detail["layer_stop"] = span[1]
                detail["n_missing"] = len(gap_layers)
            else:
                for j in interfaces:
                    origin[j] = (SURFACE,)
            detail["kind"] = SURFACE
            detail["interface"] = 0
        elif gap_layers:
            span = (gap_layers[0], gap_layers[-1])
            for j in interfaces:
                origin[j] = (GAP, span[0], span[1])
            detail["kind"] = GAP
            detail["layer_start"] = span[0]
            detail["layer_stop"] = span[1]
            detail["n_missing"] = len(gap_layers)
        else:
            for j in interfaces:
                origin[j] = (UNKNOWN,)
            detail["kind"] = UNKNOWN
        detail["interfaces"] = interfaces
        pending.append(detail)
    pending.sort(key=lambda item: item["interfaces"][0])
    return f, known, origin, pending


def _positive_weights(state: ColumnState) -> Dict[str, float]:
    return {b.name: float(b.weight) for b in state.spec.band_specs}


def solve_column(
    state: ColumnState, revision: Optional[int] = None
) -> ColumnResult:
    """Solve every band of one column in one linear pass per band."""
    spec = state.spec
    n = spec.n_layers
    weights = _positive_weights(state)
    bands: Dict[str, BandResult] = {}

    for band in spec.bands:
        top = spec.top_of(band)
        f_dn, dn_known, dn_origin, p_dn = _sweep_down(state, band, top)
        f_up, up_known, up_origin, p_up = _sweep_up(state, band, f_dn, dn_known)
        w = weights[band]
        heating = np.full(n, np.nan, dtype=np.float64)
        h_known = np.zeros(n, dtype=bool)
        for j in range(n):
            layer = state.layers[j][band]
            if layer is None:
                continue
            if layer.is_zero_thickness:
                continue
            # Both interfaces need both directions: the net input of the
            # layer is F_up[j] + F_dn[j+1] - F_up[j+1] - F_dn[j].
            if up_known[j] and up_known[j + 1] and dn_known[j + 1] and dn_known[j]:
                net = f_up[j] + f_dn[j + 1] - f_up[j + 1] - f_dn[j]
                heating[j] = w * net / float(layer.heat_capacity)
                h_known[j] = True
            elif w == 0.0:
                # This band can never change a heating rate, so its
                # contribution is a known exact zero even while its own
                # interface fluxes are still deferred.
                heating[j] = 0.0
                h_known[j] = True
        bands[band] = BandResult(
            band=band,
            weight=w,
            f_up=f_up,
            f_dn=f_dn,
            up_known=up_known,
            dn_known=dn_known,
            heating_band=heating,
            heating_band_known=h_known,
            pending_flux=p_dn + p_up,
            up_origin=up_origin,
            down_origin=dn_origin,
        )

    heating = np.full(n, np.nan, dtype=np.float64)
    heating_known = np.zeros(n, dtype=bool)
    status: List[str] = []
    heating_pending: List[dict] = []

    positive = [b for b in spec.bands if weights[b] > 0.0]

    for j in range(n):
        if not positive:
            heating[j] = 0.0
            heating_known[j] = True
            status.append(KNOWN)
            continue

        capacities = {}
        for band in positive:
            layer = state.layers[j][band]
            if layer is not None:
                capacities[band] = float(layer.heat_capacity)

        if not capacities:
            status.append(PENDING)
            heating_pending.append(
                {
                    "quantity": "heating",
                    "direction": "both",
                    "layer": j,
                    "kind": "missing_layer",
                    "layers": [j],
                    "bands": list(positive),
                    "delivered_bands": [],
                }
            )
            continue

        if len(set(capacities.values())) > 1:
            raise OpaqueError(
                f"column {spec.name!r} layer {j}: bands disagree on heat "
                f"capacity {capacities}"
            )
        capacity = next(iter(capacities.values()))

        if capacity == 0.0:
            missing = [b for b in positive if b not in capacities]
            if missing:
                # A zero thickness is only final when every contributing
                # band confirms it; otherwise a missing band could still
                # carry a positive capacity.
                status.append(PENDING)
                heating_pending.append(
                    {
                        "quantity": "heating",
                        "direction": "both",
                        "layer": j,
                        "kind": "missing_layer",
                        "layers": [j],
                        "bands": missing,
                        "delivered_bands": sorted(capacities),
                        "note": "zero thickness not yet confirmed",
                    }
                )
            else:
                status.append(ZERO_THICKNESS)
            continue

        total = 0.0
        ok = True
        for band in positive:
            layer = state.layers[j][band]
            if layer is None:
                ok = False
                heating_pending.append(
                    {
                        "quantity": "heating",
                        "direction": "both",
                        "layer": j,
                        "band": band,
                        "kind": "missing_layer",
                        "layers": [j],
                    }
                )
                continue
            br = bands[band]
            if not br.heating_band_known[j]:
                ok = False
                for direction, interface in (
                    ("up", j),
                    ("up", j + 1),
                    ("down", j),
                    ("down", j + 1),
                ):
                    mask = br.up_known if direction == "up" else br.dn_known
                    if not mask[interface]:
                        d = br.pending_for(direction, interface, "heating")
                        d["layer"] = j
                        heating_pending.append(d)
                continue
            total += br.heating_band[j]
        if ok:
            heating[j] = total
            heating_known[j] = True
            status.append(KNOWN)
        else:
            status.append(PENDING)

    return ColumnResult(
        column=spec.name,
        n_layers=n,
        bands=bands,
        heating=heating,
        heating_known=heating_known,
        heating_status=status,
        heating_pending=heating_pending,
        revision=revision,
    )


def solve_batch(
    states: Mapping[str, ColumnState], revision: Optional[int] = None
) -> BatchResult:
    return BatchResult(
        columns={
            name: solve_column(state, revision) for name, state in states.items()
        },
        revision=revision,
    )


def diff_columns(before: ColumnResult, after: ColumnResult) -> List[dict]:
    """Report every interface/layer whose value or availability changed.

    When an arrived segment is updated, unrelated released results remain
    usable; anything that became undetermined, became determined or changed
    numerically is listed by band, direction and interface/layer.
    """
    changes: List[dict] = []
    for band, b_after in after.bands.items():
        b_before = before.bands[band]
        for direction, fa, fb, ma, mb in (
            ("up", b_after.f_up, b_before.f_up, b_after.up_known, b_before.up_known),
            (
                "down",
                b_after.f_dn,
                b_before.f_dn,
                b_after.dn_known,
                b_before.dn_known,
            ),
        ):
            for j in range(len(fa)):
                if mb[j] and not ma[j]:
                    changes.append(
                        {
                            "quantity": "flux",
                            "band": band,
                            "direction": direction,
                            "interface": j,
                            "change": "became_unknown",
                            "old": float(fb[j]),
                        }
                    )
                elif ma[j] and not mb[j]:
                    changes.append(
                        {
                            "quantity": "flux",
                            "band": band,
                            "direction": direction,
                            "interface": j,
                            "change": "became_known",
                            "new": float(fa[j]),
                        }
                    )
                elif ma[j] and mb[j] and float(fa[j]) != float(fb[j]):
                    changes.append(
                        {
                            "quantity": "flux",
                            "band": band,
                            "direction": direction,
                            "interface": j,
                            "change": "value_changed",
                            "old": float(fb[j]),
                            "new": float(fa[j]),
                        }
                    )
    for j in range(after.n_layers):
        a_known = bool(after.heating_known[j])
        b_known = bool(before.heating_known[j])
        if b_known and not a_known:
            changes.append(
                {
                    "quantity": "heating",
                    "layer": j,
                    "change": "became_unknown",
                    "old": float(before.heating[j]),
                }
            )
        elif a_known and not b_known:
            changes.append(
                {
                    "quantity": "heating",
                    "layer": j,
                    "change": "became_known",
                    "new": float(after.heating[j]),
                }
            )
        elif (
            a_known
            and b_known
            and float(after.heating[j]) != float(before.heating[j])
        ):
            changes.append(
                {
                    "quantity": "heating",
                    "layer": j,
                    "change": "value_changed",
                    "old": float(before.heating[j]),
                    "new": float(after.heating[j]),
                }
            )
    return changes


def check_tolerances(
    result: ColumnResult,
    reference: ColumnResult,
    flux_abs: float,
    heating_abs: float,
) -> dict:
    """Compare released values against a float64 reference.

    Deferred entries are not failures; they are what :meth:`pending`
    reports.  A released value without a reference, or an absolute
    deviation above tolerance, is a failure.
    """
    failures: List[dict] = []
    max_flux = 0.0
    max_heating = 0.0
    released = 0
    for band, br in result.bands.items():
        ref = reference.bands.get(band)
        if ref is None:
            failures.append(
                {"quantity": "band", "band": band, "reason": "band absent in reference"}
            )
            continue
        for direction, got, want, mask, refmask in (
            ("up", br.f_up, ref.f_up, br.up_known, ref.up_known),
            ("down", br.f_dn, ref.f_dn, br.dn_known, ref.dn_known),
        ):
            for j in range(len(got)):
                if not mask[j]:
                    continue
                released += 1
                if not refmask[j]:
                    failures.append(
                        {
                            "quantity": "flux",
                            "band": band,
                            "direction": direction,
                            "interface": j,
                            "reason": "released value has no reference",
                        }
                    )
                    continue
                err = abs(float(got[j]) - float(want[j]))
                max_flux = max(max_flux, err)
                if not err <= flux_abs:
                    failures.append(
                        {
                            "quantity": "flux",
                            "band": band,
                            "direction": direction,
                            "interface": j,
                            "error": err,
                        }
                    )
    for j in range(result.n_layers):
        if not result.heating_known[j]:
            continue
        released += 1
        if not reference.heating_known[j]:
            failures.append(
                {
                    "quantity": "heating",
                    "layer": j,
                    "reason": "released value has no reference",
                }
            )
            continue
        err = abs(float(result.heating[j]) - float(reference.heating[j]))
        max_heating = max(max_heating, err)
        if not err <= heating_abs:
            failures.append({"quantity": "heating", "layer": j, "error": err})
    return {
        "ok": not failures,
        "released": released,
        "max_flux_error": max_flux,
        "max_heating_error": max_heating,
        "failures": failures,
    }
