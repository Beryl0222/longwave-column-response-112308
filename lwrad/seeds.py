"""Calibration seeds and revision-pinned requests.

A seed row is ``[column, kind, index, weight]``.  ``kind`` is one of

* ``"heating"`` -- the weighted total heating rate of layer ``index``;
* ``"up_<band>"`` / ``"down_<band>"`` -- the upward/downward interface flux
  at interface ``index``;
* ``"ground_up_<band>"`` -- the upward flux at the surface (interface 0).

The README fixes the revision of a seed as the delivery revision at which
its output first became available.  :func:`seed_revision` finds that
revision from the delivered history, so a seed can never be combined with
rows delivered later, and :func:`seed_request` attaches a value check so
the request fails loudly if the underlying row is replaced.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .exchange import DocumentReader
from .gradient import Check, GradientRequest, OutputTerm
from .model import OpaqueError
from .solver import solve_batch

__all__ = [
    "Seed",
    "parse_seed",
    "seed_revision",
    "seed_request",
    "seed_requests",
]


@dataclass(frozen=True)
class Seed:
    """One calibration seed row."""

    column: str
    kind: str
    index: int
    weight: float

    def term(self) -> OutputTerm:
        if self.kind == "heating":
            return OutputTerm(self.column, "heating", self.weight, layer=self.index)
        if self.kind.startswith("ground_up_"):
            band = self.kind[len("ground_up_"):]
            return OutputTerm(
                self.column, "flux", self.weight, band, "up", 0
            )
        if self.kind.startswith("up_"):
            band = self.kind[len("up_"):]
            return OutputTerm(
                self.column, "flux", self.weight, band, "up", self.index
            )
        if self.kind.startswith("down_"):
            band = self.kind[len("down_"):]
            return OutputTerm(
                self.column, "flux", self.weight, band, "down", self.index
            )
        raise OpaqueError(f"unknown seed kind {self.kind!r}")

    def describe(self) -> str:
        return f"{self.column}:{self.kind}[{self.index}]*{self.weight:g}"


def parse_seed(row: Sequence) -> Seed:
    if len(row) != 4:
        raise OpaqueError(f"a seed row must have 4 fields, got {len(row)}")
    return Seed(
        column=str(row[0]),
        kind=str(row[1]),
        index=int(row[2]),
        weight=float(row[3]),
    )


def seed_revision(
    reader: DocumentReader, seed: Seed, revisions: Optional[Sequence[int]] = None
) -> Optional[int]:
    """First delivered revision at which the seed's output is released."""
    term = seed.term()
    candidates = (
        sorted(revisions)
        if revisions is not None
        else sorted({packet.revision for packet in reader.packets})
    )
    for revision in candidates:
        states = reader.states_at(revision)
        result = solve_batch(states, revision=revision)
        if seed.column in result.columns and term.released(
            {seed.column: result[seed.column]}
        ):
            return revision
    return None


def seed_request(
    reader: DocumentReader,
    seed: Seed,
    revision: Optional[int] = None,
    tolerance: float = 1e-9,
) -> GradientRequest:
    """Build a revision-pinned request with a recorded-value check."""
    term = seed.term()
    resolved = revision if revision is not None else seed_revision(reader, seed)
    if resolved is None:
        raise OpaqueError(
            f"seed {seed.describe()} is never released by any delivered revision"
        )
    state = reader.build_state(seed.column, resolved)
    result = solve_batch({seed.column: state}, revision=resolved)[seed.column]
    if not term.released({seed.column: result}):
        raise OpaqueError(
            f"seed {seed.describe()} is not released at revision {resolved}"
        )
    value = term.value({seed.column: result})
    return GradientRequest(
        revision=resolved,
        terms=[term],
        checks=[Check(term, value, tolerance)],
    )


def seed_requests(
    reader: DocumentReader, tolerance: float = 1e-9
) -> List[Tuple[Seed, GradientRequest]]:
    """All seeds as requests, grouped by their own delivery revision."""
    out: List[Tuple[Seed, GradientRequest]] = []
    for row in reader.seeds:
        seed = parse_seed(row)
        out.append((seed, seed_request(reader, seed, tolerance=tolerance)))
    return out
