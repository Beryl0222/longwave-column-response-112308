"""Exact adjoint gradients for released fluxes and heating rates.

Calibration asks for the derivative of a scalar combination of *released*
interfaces and heating rates with respect to

* the top boundary flux,
* the surface emission,
* the surface reflectance, and
* every layer parameter (``t_up``, ``t_dn``, ``s_up``, ``s_dn``) and the
  physical heat capacity.

Each band's forward recurrences are affine, so one reverse sweep in each
direction gives all derivatives for all layers of that band.  A scalar made
of many output terms therefore costs ``O(n_layers)`` per band per request
batch: there is no per-layer full-column perturbation and no
full-spectrum/full-layer quadratic expansion.  Contributions that pass a
physical layer twice (upward, through the surface reflection, then downward)
are accumulated into the same per-layer gradient record.

Release rules
-------------
* Only released outputs may appear in a request; a deferred output is
  reported with its exact band/direction/layer blocker.
* A released flux behind an opaque barrier does *not* imply a released
  transmittance derivative.  ``dF/dtau`` needs the incident flux on the far
  side of the barrier; if that is undetermined, the derivative is reported
  as unavailable rather than as the guaranteed-zero flux.
* With zero reflectance the upward surface flux can be released before the
  downward flux at the surface arrives, but ``dF/drho`` still needs that
  downward flux.
* A derivative unavailable because of a missing dependency is ``None`` and
  is listed in :attr:`GradientResult.pending`; with ``strict=True`` the
  whole call raises :class:`GradientUnavailable`.

Revision safety
---------------
Every request carries the revision it was made at and, optionally, the
values it expects at that revision.  :func:`gradients` verifies those
values against the results at that revision before differentiating, so a
replaced source row can never be mixed into an older request.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .model import ColumnState, OpaqueError, RadiationError
from .solver import ColumnResult

__all__ = [
    "OutputTerm",
    "Check",
    "GradientRequest",
    "LayerGradient",
    "GradientResult",
    "GradientUnavailable",
    "RevisionMismatch",
    "gradients",
    "verify_checks",
]


class GradientUnavailable(RadiationError):
    """Raised when a requested derivative still depends on undetermined data.

    ``details`` is the same ledger shape used for deferred forward output,
    so a caller can locate the column, band, direction and layer that must
    be delivered before calibration can continue.
    """

    def __init__(self, message: str, details: Sequence[dict]):
        self.details = [dict(d) for d in details]
        super().__init__(message)

    def to_dict(self) -> dict:
        return {
            "error": "gradient_unavailable",
            "message": str(self),
            "details": [dict(d) for d in self.details],
        }


class RevisionMismatch(RadiationError):
    """A request was checked against results from a different revision."""

    def __init__(self, expected: int, actual: Optional[int], term: Optional[dict] = None):
        self.expected = expected
        self.actual = actual
        self.term = term
        message = (
            f"gradient request pins revision {expected} but the results are "
            f"at revision {actual}"
        )
        if term is not None:
            message += f" (first mismatching term: {term})"
        super().__init__(message)

    def to_dict(self) -> dict:
        return {
            "error": "revision_mismatch",
            "expected": self.expected,
            "actual": self.actual,
            "term": self.term,
        }


@dataclass(frozen=True)
class OutputTerm:
    """One linear term of the scalar whose gradient is requested.

    ``kind="flux"`` uses ``band``, ``direction`` (``"up"``/``"down"``) and
    ``interface``.  ``kind="heating"`` uses ``layer`` and refers to the
    total heating rate of that physical layer summed over bands with their
    weights.  ``weight`` is the coefficient of the term in the scalar.
    """

    column: str
    kind: str
    weight: float = 1.0
    band: Optional[str] = None
    direction: Optional[str] = None
    interface: Optional[int] = None
    layer: Optional[int] = None

    def __post_init__(self) -> None:
        if self.kind not in ("flux", "heating"):
            raise OpaqueError(f"unknown output kind {self.kind!r}")
        if self.kind == "flux":
            if self.band is None or self.direction not in ("up", "down"):
                raise OpaqueError("a flux term needs a band and a direction")
            if self.interface is None:
                raise OpaqueError("a flux term needs an interface")
        elif self.layer is None:
            raise OpaqueError("a heating term needs a layer")

    def key(self) -> dict:
        return {
            "column": self.column,
            "kind": self.kind,
            "band": self.band,
            "direction": self.direction,
            "interface": self.interface,
            "layer": self.layer,
        }

    def describe(self) -> str:
        if self.kind == "flux":
            return (
                f"{self.column}:flux[{self.band},{self.direction},"
                f"{self.interface}]*{self.weight:g}"
            )
        return f"{self.column}:heating[{self.layer}]*{self.weight:g}"

    # -- value extraction -------------------------------------------------
    def value(self, results: Dict[str, ColumnResult]) -> float:
        result = results[self.column]
        if self.kind == "flux":
            br = result.bands[self.band]
            mask = br.up_known if self.direction == "up" else br.dn_known
            if not bool(mask[self.interface]):
                raise KeyError("deferred")
            arr = br.f_up if self.direction == "up" else br.f_dn
            return float(arr[self.interface])
        if not bool(result.heating_known[self.layer]):
            raise KeyError("deferred")
        return float(result.heating[self.layer])

    def released(self, results: Dict[str, ColumnResult]) -> bool:
        try:
            self.value(results)
        except KeyError:
            return False
        return True


@dataclass(frozen=True)
class Check:
    """A recorded value a request wants verified at its revision."""

    term: OutputTerm
    value: float
    tolerance: float = 1e-9


@dataclass
class GradientRequest:
    """A revision-pinned gradient request."""

    revision: int
    terms: Sequence[OutputTerm] = field(default_factory=tuple)
    checks: Sequence[Check] = field(default_factory=tuple)

    def columns(self) -> List[str]:
        seen: List[str] = []
        for term in self.terms:
            if term.column not in seen:
                seen.append(term.column)
        return seen

    def terms_for(self, column: str) -> List[OutputTerm]:
        return [t for t in self.terms if t.column == column]


@dataclass
class LayerGradient:
    """Adjoint derivatives and their availability for one layer/band.

    A ``None`` field marks a derivative that cannot be determined yet; the
    matching ledger entry explains which incident flux is missing.
    """

    t_up: Optional[float] = 0.0
    t_dn: Optional[float] = 0.0
    s_up: Optional[float] = 0.0
    s_dn: Optional[float] = 0.0

    def as_dict(self) -> dict:
        return {
            "t_up": self.t_up,
            "t_dn": self.t_dn,
            "s_up": self.s_up,
            "s_dn": self.s_dn,
        }

    def complete(self) -> bool:
        return all(v is not None for v in self.as_dict().values())


@dataclass
class GradientResult:
    """Gradients of one scalar combination keyed by column/band/layer."""

    revision: Optional[int] = None
    top: Dict[Tuple[str, str], Optional[float]] = field(default_factory=dict)
    bottom_emission: Dict[Tuple[str, str], Optional[float]] = field(
        default_factory=dict
    )
    reflectance: Dict[Tuple[str, str], Optional[float]] = field(
        default_factory=dict
    )
    layer: Dict[Tuple[str, str, int], LayerGradient] = field(default_factory=dict)
    capacity: Dict[Tuple[str, int], Optional[float]] = field(default_factory=dict)
    pending: List[dict] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return not self.pending

    def for_layer(self, column: str, band: str, layer: int) -> LayerGradient:
        return self.layer[(column, band, layer)]

    def raise_if_incomplete(self) -> None:
        if not self.pending:
            return
        lines = []
        for item in self.pending:
            lines.append(
                "quantity={quantity} reason={reason} column={column} "
                "band={band} direction={direction} layer={layer} "
                "interface={interface} parameter={parameter} "
                "missing={missing}".format(
                    quantity=item.get("quantity", "gradient"),
                    reason=item.get("reason", "?"),
                    column=item.get("column", "?"),
                    band=item.get("band", "-"),
                    direction=item.get("direction", "-"),
                    layer=item.get("layer", "-"),
                    interface=item.get("interface", "-"),
                    parameter=item.get("parameter", "-"),
                    missing=item.get("layer_start", item.get("missing", "-")),
                )
            )
        raise GradientUnavailable(
            "gradient cannot be released: " + "; ".join(lines), self.pending
        )

    def summary(self) -> dict:
        def k2(key: Tuple[str, str]) -> str:
            return f"{key[0]}/{key[1]}"

        layers: Dict[str, Dict[str, Dict[str, dict]]] = {}
        for (col, band, j), grad in sorted(self.layer.items()):
            layers.setdefault(col, {}).setdefault(band, {})[str(j)] = grad.as_dict()
        return {
            "revision": self.revision,
            "complete": self.complete,
            "top": {k2(k): v for k, v in self.top.items()},
            "bottom_emission": {
                k2(k): v for k, v in self.bottom_emission.items()
            },
            "reflectance": {k2(k): v for k, v in self.reflectance.items()},
            "layer": layers,
            "capacity": {f"{c}/{j}": v for (c, j), v in self.capacity.items()},
            "pending": [dict(p) for p in self.pending],
        }


def verify_checks(
    request: GradientRequest,
    results: Dict[str, ColumnResult],
) -> None:
    """Verify recorded values at the request's revision.

    Raises :class:`RevisionMismatch` if the supplied results are from a
    different revision or a checked value differs within tolerance.  This
    is what keeps an old request from being differentiated against a
    source row that has since been replaced.
    """
    for column in request.columns():
        result = results.get(column)
        if result is None:
            raise RevisionMismatch(request.revision, None)
        if result.revision is not None and result.revision != request.revision:
            raise RevisionMismatch(request.revision, result.revision)
    for check in request.checks:
        try:
            value = check.term.value(results)
        except KeyError:
            raise GradientUnavailable(
                f"cannot verify {check.term.describe()}: output is not released",
                [
                    {
                        "quantity": "gradient",
                        "reason": "check_output_not_released",
                        **check.term.key(),
                    }
                ],
            ) from None
        if not abs(value - float(check.value)) <= float(check.tolerance):
            raise RevisionMismatch(
                request.revision,
                request.revision,
                {
                    **check.term.key(),
                    "expected": float(check.value),
                    "actual": value,
                    "tolerance": float(check.tolerance),
                },
            )


def _capacity_for_heating(
    state: ColumnState, layer: int, weights: Dict[str, float]
) -> Optional[float]:
    for band in state.spec.bands:
        if weights[band] <= 0.0:
            continue
        data = state.layers[layer][band]
        if data is not None:
            return float(data.heat_capacity)
    return None


def _column_gradients(
    state: ColumnState,
    result: ColumnResult,
    terms: Sequence[OutputTerm],
    request_revision: Optional[int],
) -> GradientResult:
    spec = state.spec
    n = spec.n_layers
    column = spec.name
    weights = {b.name: float(b.weight) for b in spec.band_specs}

    out = GradientResult(revision=request_revision)
    for band in spec.bands:
        out.top[(column, band)] = 0.0
        out.bottom_emission[(column, band)] = 0.0
        out.reflectance[(column, band)] = 0.0
        for j in range(n):
            out.layer[(column, band, j)] = LayerGradient()
    for j in range(n):
        out.capacity[(column, j)] = 0.0

    pending = out.pending

    def add_pending(reason: str, **kw) -> None:
        item = {"quantity": "gradient", "reason": reason, "column": column}
        item.update(kw)
        pending.append(item)

    # ---- 1. every requested output must be released ---------------------
    valid_flux: List[OutputTerm] = []
    valid_heating: List[OutputTerm] = []
    for term in terms:
        if term.kind == "flux":
            br = result.bands.get(term.band)
            if br is None:
                add_pending(
                    "unknown_band",
                    band=term.band,
                    direction=term.direction,
                    interface=term.interface,
                )
                continue
            mask = br.up_known if term.direction == "up" else br.dn_known
            if not bool(mask[term.interface]):
                detail = br.pending_for(term.direction, term.interface, "gradient")
                detail["reason"] = "output_not_released"
                detail["column"] = column
                pending.append(detail)
                continue
            valid_flux.append(term)
        else:
            if not bool(result.heating_known[term.layer]):
                detail = {
                    "quantity": "gradient",
                    "reason": "output_not_released",
                    "column": column,
                    "layer": term.layer,
                    "direction": "both",
                }
                for item in result.heating_pending:
                    if item.get("layer") == term.layer:
                        detail.update(
                            {k: v for k, v in item.items() if k != "quantity"}
                        )
                        break
                pending.append(detail)
                continue
            valid_heating.append(term)

    # ---- 2. capacity derivative (local to the heating rate) ------------
    has_positive = any(weights[b] > 0.0 for b in spec.bands)
    for term in valid_heating:
        j = int(term.layer)
        key = (column, j)
        if not has_positive:
            # No band contributes; the released heating is identically zero
            # whatever the capacity is.
            continue
        capacity = _capacity_for_heating(state, j, weights)
        if capacity is None:
            add_pending(
                "capacity_derivative_undefined",
                layer=j,
                direction="both",
                parameter="heat_capacity",
            )
            out.capacity[key] = None
            continue
        if out.capacity[key] is None:
            continue
        if capacity == 0.0:
            # A zero-thickness layer has no heating rate, so no capacity
            # derivative can exist.
            out.capacity[key] = None
            add_pending(
                "capacity_derivative_undefined",
                layer=j,
                direction="both",
                parameter="heat_capacity",
                detail="zero thickness",
            )
            continue
        out.capacity[key] += -term.weight * float(result.heating[j]) / capacity

    # ---- 3. one adjoint sweep per band ---------------------------------
    for band in spec.bands:
        w = weights[band]
        br = result.bands[band]
        flux_terms = [t for t in valid_flux if t.band == band]
        if not flux_terms and not valid_heating:
            continue

        lam_up = np.zeros(n + 1, dtype=np.float64)
        lam_dn = np.zeros(n + 1, dtype=np.float64)

        for term in flux_terms:
            value = float(term.weight)
            if term.direction == "up":
                lam_up[int(term.interface)] += value
            else:
                lam_dn[int(term.interface)] += value

        if w > 0.0:
            for term in valid_heating:
                j = int(term.layer)
                data = state.layers[j][band]
                if data is None:
                    continue
                capacity = float(data.heat_capacity)
                if capacity == 0.0:
                    continue
                k = float(term.weight) * w / capacity
                lam_up[j] += k
                lam_up[j + 1] -= k
                lam_dn[j + 1] += k
                lam_dn[j] -= k

        # -- upward reverse sweep -------------------------------------
        stopped_up = False
        for j in range(n - 1, -1, -1):
            lam = lam_up[j + 1]
            if lam == 0.0:
                continue
            data = state.layers[j][band]
            if data is None:
                add_pending(
                    "gradient_crosses_missing_layer",
                    band=band,
                    direction="up",
                    layer=j,
                    interfaces=[j, j + 1],
                    layer_start=j,
                    layer_stop=j,
                )
                stopped_up = True
                break
            grad = out.layer[(column, band, j)]
            if bool(br.up_known[j]):
                grad.t_up = (grad.t_up or 0.0) + lam * float(br.f_up[j])
            else:
                grad.t_up = None
                detail = br.pending_for("up", j, "gradient")
                detail.update(
                    {
                        "reason": "incident_flux_missing",
                        "column": column,
                        "layer": j,
                        "parameter": "t_up",
                        "note": "released barrier flux does not determine "
                        "the transmittance derivative",
                    }
                )
                pending.append(detail)
            grad.s_up = (grad.s_up or 0.0) + lam
            lam_up[j] += float(data.t_up) * lam

        # -- surface coupling ----------------------------------------
        key = (column, band)
        if stopped_up:
            # The upward adjoint was cut off by an undelivered layer, so the
            # surface-level derivatives are themselves undetermined rather
            # than zero.
            out.bottom_emission[key] = None
            add_pending(
                "gradient_crosses_missing_layer",
                band=band,
                direction="up",
                parameter="bottom_emission",
                note="upward adjoint reaches a missing layer before the "
                "surface",
            )
            if out.reflectance[key] is not None:
                out.reflectance[key] = None
                add_pending(
                    "gradient_crosses_missing_layer",
                    band=band,
                    direction="up",
                    parameter="reflectance",
                    note="upward adjoint reaches a missing layer before the "
                    "surface",
                )
        else:
            lam_surface = float(lam_up[0])
            if lam_surface != 0.0:
                out.bottom_emission[key] = (
                    (out.bottom_emission[key] or 0.0) + lam_surface
                )
                if bool(br.dn_known[0]):
                    out.reflectance[key] = (
                        (out.reflectance[key] or 0.0)
                        + lam_surface * float(br.f_dn[0])
                    )
                elif out.reflectance[key] is not None:
                    out.reflectance[key] = None
                    detail = br.pending_for("down", 0, "gradient")
                    detail.update(
                        {
                            "reason": "incident_flux_missing",
                            "column": column,
                            "band": band,
                            "parameter": "reflectance",
                            "layer": 0,
                            "note": "reflectance derivative needs the "
                            "downward flux at the surface",
                        }
                    )
                    pending.append(detail)
                rho = spec.reflectance_of(band)
                if rho != 0.0:
                    lam_dn[0] += rho * lam_surface

        # -- downward reverse sweep ----------------------------------
        stopped_down = False
        for j in range(n):
            lam = lam_dn[j]
            if lam == 0.0:
                continue
            data = state.layers[j][band]
            if data is None:
                add_pending(
                    "gradient_crosses_missing_layer",
                    band=band,
                    direction="down",
                    layer=j,
                    interfaces=[j, j + 1],
                    layer_start=j,
                    layer_stop=j,
                )
                stopped_down = True
                break
            grad = out.layer[(column, band, j)]
            if bool(br.dn_known[j + 1]):
                grad.t_dn = (grad.t_dn or 0.0) + lam * float(br.f_dn[j + 1])
            else:
                grad.t_dn = None
                detail = br.pending_for("down", j + 1, "gradient")
                detail.update(
                    {
                        "reason": "incident_flux_missing",
                        "column": column,
                        "layer": j,
                        "parameter": "t_dn",
                        "note": "released barrier flux does not determine "
                        "the transmittance derivative",
                    }
                )
                pending.append(detail)
            grad.s_dn = (grad.s_dn or 0.0) + lam
            lam_dn[j + 1] += float(data.t_dn) * lam

        if stopped_down:
            out.top[key] = None
        else:
            out.top[key] = (out.top[key] or 0.0) + float(lam_dn[n])

    return out


def gradients(
    states: Dict[str, ColumnState],
    results: Dict[str, ColumnResult],
    request: GradientRequest,
    strict: bool = True,
) -> GradientResult:
    """Differentiate the request's scalar combination.

    ``states`` and ``results`` must be the snapshot at ``request.revision``;
    recorded checks are verified first.  With ``strict=True`` any derivative
    that still depends on undelivered data raises
    :class:`GradientUnavailable`; with ``strict=False`` it is ``None`` and
    listed in :attr:`GradientResult.pending`.
    """
    verify_checks(request, results)
    combined = GradientResult(revision=request.revision)
    for column in request.columns():
        if column not in results or column not in states:
            raise OpaqueError(f"column {column!r} is not part of this batch")
        part = _column_gradients(
            states[column],
            results[column],
            request.terms_for(column),
            request.revision,
        )
        combined.top.update(part.top)
        combined.bottom_emission.update(part.bottom_emission)
        combined.reflectance.update(part.reflectance)
        combined.layer.update(part.layer)
        combined.capacity.update(part.capacity)
        combined.pending.extend(part.pending)
    if strict:
        combined.raise_if_incomplete()
    return combined
