"""Long-wave radiation column assembly and parameter calibration.

The package has four layers:

``lwrad.model``
    Physical data types (:class:`BandSpec`, :class:`LayerData`,
    :class:`ColumnSpec`, :class:`ColumnState`).  Missing layers are
    ``None``; delivered zero-thickness layers have ``heat_capacity == 0``.

``lwrad.solver``
    Forward assembly.  One downward and one upward scan per band, so the
    cost is linear in layers; partial delivery releases exactly the
    determined interfaces and records every deferred one.

``lwrad.gradient``
    Exact adjoint gradients of released fluxes and heating rates, with an
    explicit ledger of derivatives that still depend on undelivered data.

``lwrad.exchange`` / ``lwrad.api``
    Revision-aware loading of the project exchange document, batch runs and
    revision-pinned gradient requests.

Typical use::

    from lwrad import DocumentReader, OutputTerm, GradientRequest, run_document
    from lwrad.api import request_gradients

    reader = DocumentReader.from_dict(document)
    run = run_document(reader, revision=2, previous=1)
    run["summary"]["pending"]           # what is deferred and why
    run["changes"]                      # what an update changed

    request = GradientRequest(
        revision=2,
        terms=[OutputTerm("A", "heating", 1.0, layer=1)],
    )
    request_gradients(reader, request)
"""
from .api import (
    diff_batches,
    request_gradients,
    run_document,
    run_states,
)
from .exchange import DocumentReader, Packet, build_state, load_exchange, revision_snapshot
from .gradient import (
    Check,
    GradientRequest,
    GradientResult,
    GradientUnavailable,
    LayerGradient,
    OutputTerm,
    RevisionMismatch,
    gradients,
    verify_checks,
)
from .seeds import (
    Seed,
    parse_seed,
    seed_request,
    seed_requests,
    seed_revision,
)
from .model import (
    BandSpec,
    ColumnSpec,
    ColumnState,
    InputError,
    LayerData,
    OpaqueError,
    RadiationError,
)
from .solver import (
    BatchResult,
    BandResult,
    ColumnResult,
    check_tolerances,
    diff_columns,
    solve_batch,
    solve_column,
)

__all__ = [
    "BandSpec",
    "BandResult",
    "BatchResult",
    "Check",
    "ColumnResult",
    "ColumnSpec",
    "ColumnState",
    "DocumentReader",
    "GradientRequest",
    "GradientResult",
    "GradientUnavailable",
    "InputError",
    "LayerData",
    "LayerGradient",
    "OpaqueError",
    "OutputTerm",
    "Packet",
    "RadiationError",
    "RevisionMismatch",
    "Seed",
    "build_state",
    "check_tolerances",
    "diff_batches",
    "diff_columns",
    "gradients",
    "load_exchange",
    "parse_seed",
    "request_gradients",
    "revision_snapshot",
    "run_document",
    "run_states",
    "seed_request",
    "seed_requests",
    "seed_revision",
    "solve_batch",
    "solve_column",
    "verify_checks",
]
