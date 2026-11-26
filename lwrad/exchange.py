"""Assemble segmented column packets from an exchange document.

The exchange document describes the same physical columns through packets
that may arrive at different times and from different ends of the column.
This module turns the document into :class:`~lwrad.model.ColumnState`
snapshots at any delivered revision, honouring packet order and
row replacements.

Revision semantics
------------------
* Packets are applied in the order they are listed, which is the order the
  project submitted them.  A packet's ``revision`` number must not decrease.
* ``{"replaces": R, "revision": V, "row": [...]}`` withdraws the row that
  packet ``R`` introduced at the same column/layer/band and inserts the new
  row at revision ``V``.
* A layer/band that has not been submitted at the selected revision is
  ``None`` (not arrived).  Absent data is never read ahead.

Nothing here mutates the input document.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .model import (
    BandSpec,
    ColumnSpec,
    ColumnState,
    InputError,
    LayerData,
    OpaqueError,
)

__all__ = [
    "Packet",
    "DocumentReader",
    "revision_snapshot",
    "build_state",
    "load_exchange",
]

_ROW_COLUMNS = 8


@dataclass(frozen=True)
class Packet:
    """One submission packet."""

    revision: int
    rows: Tuple[int, ...] = ()
    replaces: Optional[int] = None
    row: Optional[Tuple] = None

    def __post_init__(self) -> None:
        if int(self.revision) < 0:
            raise OpaqueError("revision must be non-negative")
        if (self.replaces is None) != (self.row is None):
            raise OpaqueError(
                "a replacement packet needs exactly 'replaces' and 'row'"
            )
        if self.row is not None and len(self.row) != _ROW_COLUMNS:
            raise OpaqueError(
                f"replacement row must have {_ROW_COLUMNS} fields, "
                f"got {len(self.row)}"
            )


@dataclass
class DocumentReader:
    """Validated, immutable view of an exchange document."""

    columns: Dict[str, int]
    band_specs: List[BandSpec]
    rows: List[list]
    endpoints: Dict[str, dict]
    packets: List[Packet]
    seeds: List[list]
    tolerances: Dict[str, float]

    # -- construction ----------------------------------------------------
    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> "DocumentReader":
        try:
            columns = document["columns"]
            bands = document["bands"]
            rows = document["rows"]
            endpoints = document["endpoints"]
            packets_raw = document["packets"]
            seeds = document.get("seeds", [])
            tolerances = document.get("tolerances", {})
        except KeyError as exc:
            raise OpaqueError(f"exchange document missing key {exc}") from None

        band_specs = [BandSpec(str(name), float(weight)) for name, weight in bands.items()]
        if not band_specs:
            raise OpaqueError("exchange document declares no bands")

        cols = {str(name): int(count) for name, count in columns.items()}
        for name, count in cols.items():
            if count < 0:
                raise OpaqueError(f"column {name!r}: negative layer count")
            if name not in endpoints:
                raise OpaqueError(f"column {name!r}: missing endpoints")
            ep = endpoints[name]
            for key in ("top", "bottom_emission", "reflectance"):
                if key not in ep:
                    raise OpaqueError(
                        f"column {name!r}: endpoints missing {key!r}"
                    )

        row_list = [list(r) for r in rows]
        for index, row in enumerate(row_list):
            if len(row) != _ROW_COLUMNS:
                raise OpaqueError(
                    f"row {index}: expected {_ROW_COLUMNS} fields, got {len(row)}"
                )
            if row[0] not in cols:
                raise OpaqueError(f"row {index}: unknown column {row[0]!r}")
            if row[2] not in [b.name for b in band_specs]:
                raise OpaqueError(f"row {index}: unknown band {row[2]!r}")

        packets: List[Packet] = []
        previous = -1
        for raw in packets_raw:
            revision = int(raw["revision"])
            if revision < previous:
                raise OpaqueError(
                    "packet revisions must be non-decreasing in submission order"
                )
            previous = revision
            if "row" in raw:
                packets.append(
                    Packet(
                        revision=revision,
                        replaces=int(raw["replaces"]),
                        row=tuple(raw["row"]),
                    )
                )
            else:
                packets.append(
                    Packet(
                        revision=revision,
                        rows=tuple(int(i) for i in raw.get("rows", ())),
                    )
                )
        for packet in packets:
            for index in packet.rows:
                if not (0 <= index < len(row_list)):
                    raise OpaqueError(
                        f"packet {packet.revision}: row index {index} out of range"
                    )

        return cls(
            columns=cols,
            band_specs=band_specs,
            rows=row_list,
            endpoints={k: dict(v) for k, v in endpoints.items()},
            packets=packets,
            seeds=[list(s) for s in seeds],
            tolerances={k: float(v) for k, v in tolerances.items()},
        )

    # -- geometry --------------------------------------------------------
    def spec(self, column: str) -> ColumnSpec:
        if column not in self.columns:
            raise OpaqueError(f"unknown column {column!r}")
        ep = self.endpoints[column]
        return ColumnSpec(
            name=column,
            n_layers=self.columns[column],
            band_specs=list(self.band_specs),
            top=[float(v) for v in ep["top"]],
            bottom_emission=[float(v) for v in ep["bottom_emission"]],
            reflectance=[float(v) for v in ep["reflectance"]],
        )

    def tolerance(self, key: str, default: float = 1e-9) -> float:
        return float(self.tolerances.get(key, default))

    # -- delivered rows --------------------------------------------------
    def rows_at(self, revision: int) -> Dict[Tuple[str, int, str], list]:
        """Return the effective rows at ``revision``.

        Packets with revision ``<= revision`` are applied in order.  A
        replacement withdraws the row that the referenced packet introduced
        for the same column/layer/band and inserts the new row.  Rows that
        arrive only at a later revision are never visible here.
        """
        effective: Dict[Tuple[str, int, str], list] = {}
        introduced: Dict[int, List[Tuple[str, int, str]]] = {}
        for packet in self.packets:
            if packet.revision > revision:
                break
            if packet.replaces is not None:
                key = (packet.row[0], int(packet.row[1]), str(packet.row[2]))
                old = introduced.get(packet.replaces, [])
                if key not in old:
                    raise OpaqueError(
                        f"revision {packet.revision}: replacement targets "
                        f"column={key[0]} layer={key[1]} band={key[2]} which "
                        f"revision {packet.replaces} did not introduce"
                    )
                old.remove(key)
                if effective.get(key) is None:
                    raise OpaqueError(
                        f"revision {packet.revision}: replacement target "
                        f"column={key[0]} layer={key[1]} band={key[2]} is "
                        "already withdrawn"
                    )
                effective.pop(key, None)
                effective[key] = list(packet.row)
                introduced.setdefault(packet.revision, []).append(key)
            else:
                for index in packet.rows:
                    row = self.rows[index]
                    key = (row[0], int(row[1]), str(row[2]))
                    if key in effective:
                        raise OpaqueError(
                            f"packet {packet.revision}: row {index} duplicates "
                            f"column={key[0]} layer={key[1]} band={key[2]}"
                        )
                    effective[key] = list(row)
                    introduced.setdefault(packet.revision, []).append(key)
        return effective

    def build_state(self, column: str, revision: int) -> ColumnState:
        state = ColumnState(spec=self.spec(column))
        for (col, layer, band), row in self.rows_at(revision).items():
            if col != column:
                continue
            state.set_layer(
                layer,
                band,
                LayerData(
                    t_up=float(row[3]),
                    t_dn=float(row[4]),
                    s_up=float(row[5]),
                    s_dn=float(row[6]),
                    heat_capacity=float(row[7]),
                ),
            )
        return state

    def states_at(self, revision: int) -> Dict[str, ColumnState]:
        return {
            column: self.build_state(column, revision)
            for column in self.columns
        }

    def revision_of_row(self, column: str, layer: int, band: str) -> Optional[int]:
        """Revision at which ``column/layer/band`` last changed, if any."""
        found: Optional[int] = None
        current = self.rows_at(max(p.revision for p in self.packets) if self.packets else 0)
        key = (column, layer, band)
        if key not in current:
            return None
        for packet in self.packets:
            if packet.replaces is not None:
                row = packet.row
                if (row[0], int(row[1]), str(row[2])) == key:
                    found = packet.revision
            else:
                for index in packet.rows:
                    row = self.rows[index]
                    if (row[0], int(row[1]), str(row[2])) == key:
                        found = packet.revision
        return found


def revision_snapshot(
    document: Mapping[str, Any], revision: int
) -> Dict[str, ColumnState]:
    """Build every column state as delivered by ``revision``."""
    return DocumentReader.from_dict(document).states_at(revision)


def build_state(
    document: Mapping[str, Any], column: str, revision: int
) -> ColumnState:
    return DocumentReader.from_dict(document).build_state(column, revision)


def load_exchange(path: str | Path) -> DocumentReader:
    return DocumentReader.from_dict(
        json.loads(Path(path).read_text(encoding="utf-8"))
    )
