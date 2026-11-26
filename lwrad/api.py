"""Batch entry points for the radiation team.

``run_document`` evaluates every column of the project exchange at a chosen
delivered revision and returns a machine-readable account of what was
released, what was deferred, and (when comparing two revisions) which
interfaces and layers changed.

``request_gradients`` resolves the revision a calibration request was made
at, verifies its recorded values, and differentiates without a per-layer
full-column perturbation.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Union

from .exchange import DocumentReader
from .gradient import GradientRequest, GradientResult, gradients
from .model import ColumnState
from .solver import BatchResult, ColumnResult, diff_columns, solve_batch

__all__ = [
    "run_document",
    "run_states",
    "request_gradients",
    "diff_batches",
]


def run_states(
    states: Mapping[str, ColumnState], revision: Optional[int] = None
) -> BatchResult:
    return solve_batch(states, revision=revision)


def run_document(
    document: Union[Mapping, DocumentReader],
    revision: int,
    previous: Optional[int] = None,
) -> Dict[str, object]:
    """Evaluate one delivered revision of an exchange document.

    Returns a dictionary with the :class:`BatchResult`, its summary, and,
    when ``previous`` is given, the per-column diff against that revision.
    """
    reader = (
        document
        if isinstance(document, DocumentReader)
        else DocumentReader.from_dict(document)
    )
    result = solve_batch(reader.states_at(revision), revision=revision)
    payload: Dict[str, object] = {
        "revision": revision,
        "result": result,
        "summary": result.summary(),
    }
    if previous is not None:
        before = solve_batch(reader.states_at(previous), revision=previous)
        payload["changes"] = {
            column: diff_columns(before[column], result[column])
            for column in result.columns
        }
        payload["previous_revision"] = previous
    return payload


def diff_batches(before: BatchResult, after: BatchResult) -> Dict[str, List[dict]]:
    return {
        column: diff_columns(before[column], after[column])
        for column in after.columns
        if column in before.columns
    }


def request_gradients(
    document: Union[Mapping, DocumentReader],
    request: GradientRequest,
    strict: bool = True,
) -> GradientResult:
    """Resolve ``request.revision`` and differentiate it.

    The state and the forward result are always derived from the same
    revision snapshot, so a row replaced at a later revision cannot leak
    into an older request.  Recorded checks are verified by
    :func:`lwrad.gradient.gradients`.
    """
    reader = (
        document
        if isinstance(document, DocumentReader)
        else DocumentReader.from_dict(document)
    )
    states = reader.states_at(request.revision)
    results = solve_batch(states, revision=request.revision)
    return gradients(
        states,
        {name: result for name, result in results.columns.items()},
        request,
        strict=strict,
    )
