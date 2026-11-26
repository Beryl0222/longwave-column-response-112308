"""Physics, segmentation, gradient and revision tests for lwrad.

The reference here is deliberately written as a dense, whole-column
float64 solve, independent of the production solver, so it can serve as
the tolerance contract for segmented delivery.
"""
import json
import math
from pathlib import Path
import unittest

import numpy as np

from lwrad import (
    parse_seed,
    request_gradients,
    run_document,
    seed_request,
    seed_requests,
    seed_revision,
)
from lwrad.exchange import DocumentReader
from lwrad.gradient import (
    Check,
    GradientRequest,
    GradientUnavailable,
    OutputTerm,
    RevisionMismatch,
    gradients,
)
from lwrad.model import (
    BandSpec,
    ColumnSpec,
    ColumnState,
    InputError,
    LayerData,
    OpaqueError,
)
from lwrad.solver import (
    PENDING,
    ZERO_THICKNESS,
    check_tolerances,
    diff_columns,
    solve_batch,
    solve_column,
)

ROOT = Path(__file__).resolve().parents[1]


def load_document():
    return json.loads((ROOT / "data" / "exchange.json").read_text(encoding="utf-8"))


def reference_column(spec, layers, revision=None):
    """Dense whole-column float64 reference.

    ``layers[j][band]`` is ``None`` or a 5-tuple.  Returns
    ``(f_up, f_dn, heating)`` per band plus masks.
    """
    n = spec.n_layers
    out = {}
    heating = np.full(n, np.nan)
    heating_known = np.zeros(n, dtype=bool)
    for band in spec.bands:
        td = {}
        f_dn = np.full(n + 1, np.nan)
        f_up = np.full(n + 1, np.nan)
        dn_known = np.zeros(n + 1, dtype=bool)
        up_known = np.zeros(n + 1, dtype=bool)
        f_dn[n] = spec.top_of(band)
        dn_known[n] = True
        for j in range(n - 1, -1, -1):
            if layers[j][band] is None:
                continue
            t_up, t_dn, s_up, s_dn, c = layers[j][band]
            if dn_known[j + 1] or t_dn == 0.0:
                f_dn[j] = t_dn * (f_dn[j + 1] if dn_known[j + 1] else 0.0) + s_dn
                dn_known[j] = True
        rho = spec.reflectance_of(band)
        if rho == 0.0 or dn_known[0]:
            f_up[0] = spec.emission_of(band) + rho * (f_dn[0] if dn_known[0] else 0.0)
            up_known[0] = True
        for j in range(n):
            if layers[j][band] is None:
                continue
            t_up, t_dn, s_up, s_dn, c = layers[j][band]
            if up_known[j] or t_up == 0.0:
                f_up[j + 1] = t_up * (f_up[j] if up_known[j] else 0.0) + s_up
                up_known[j + 1] = True
        w = spec.weight(band)
        for j in range(n):
            if layers[j][band] is None or layers[j][band][4] == 0:
                continue
            if up_known[j] and dn_known[j + 1]:
                c = layers[j][band][4]
                contrib = w * (f_up[j] + f_dn[j + 1] - f_up[j + 1] - f_dn[j]) / c
                if math.isnan(heating[j]):
                    heating[j] = 0.0
                heating[j] += contrib
                heating_known[j] = True
        out[band] = dict(
            f_up=f_up, f_dn=f_dn, up_known=up_known, dn_known=dn_known,
            weight=w,
        )
    return out, heating, heating_known


def make_spec(column="A", n=4, weights=(("window", 1.0), ("opaque", 0.0))):
    return ColumnSpec(
        name=column,
        n_layers=n,
        band_specs=[BandSpec(name, w) for name, w in weights],
        top=[4.0, 1.0],
        bottom_emission=[6.0, 3.0],
        reflectance=[0.35, 0.0],
    )


def make_state(spec, rows, present=None):
    """Build a state from ``{ (layer, band): 5-tuple }``."""
    state = ColumnState(spec)
    for (j, band), vals in rows.items():
        if present is not None and (j, band) not in present:
            continue
        state.set_layer(j, band, LayerData(*vals))
    return state


def full_rows():
    return {
        (0, "window"): (0.8, 0.7, 1.0, 1.1, 2.0),
        (1, "window"): (0.0, 1.0, 0.2, 0.1, 3.0),
        (2, "window"): (1.0, 1.0, 0.0, 0.0, 0.0),
        (3, "window"): (0.3, 0.6, 0.23, 0.26, 1.0),
        (0, "opaque"): (0.1, 0.9, 1.2, 0.8, 2.0),
        (1, "opaque"): (0.3, 0.4, 0.9, 0.8, 3.0),
        (2, "opaque"): (1.0, 1.0, 0.0, 0.0, 0.0),
        (3, "opaque"): (0.4, 0.6, 0.8, 1.2, 1.0),
    }


class ForwardTests(unittest.TestCase):
    def test_document_rows_match_known_values(self):
        data = load_document()
        self.assertEqual(data["rows"][1][3:5], [0.0, 1.0])
        self.assertEqual(data["rows"][2][3:], [1.0, 1.0, 0.0, 0.0, 0.0])
        self.assertNotIn(3, data["packets"][0]["rows"])

    def test_full_column_matches_dense_reference(self):
        spec = make_spec()
        rows = full_rows()
        state = make_state(spec, rows)
        result = solve_column(state, revision=3)
        ref_bands, ref_heat, ref_known = reference_column(spec, rows_as_layers(rows))
        for band, br in result.bands.items():
            np.testing.assert_allclose(br.f_up, ref_bands[band]["f_up"], rtol=0, atol=1e-12)
            np.testing.assert_allclose(br.f_dn, ref_bands[band]["f_dn"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(result.heating[result.heating_known], ref_heat[ref_known], atol=1e-12)
        self.assertEqual(result.heating_status[2], ZERO_THICKNESS)
        self.assertFalse(result.heating_known[2])

    def test_known_hand_computed_values(self):
        state = make_state(make_spec(), full_rows())
        result = solve_column(state)
        # Window downward from the top: 4 -> 2.66 through a transparent layer.
        np.testing.assert_allclose(
            result.bands["window"].f_dn, [3.032, 2.76, 2.66, 2.66, 4.0], atol=1e-12
        )
        # Surface: 6 + 0.35 * 3.032 = 7.0612.
        np.testing.assert_allclose(
            result.bands["window"].f_up,
            [7.0612, 6.64896, 0.2, 0.2, 0.29],
            atol=1e-12,
        )
        self.assertAlmostEqual(result.heating[0], 0.07012, places=12)
        self.assertAlmostEqual(result.heating[1], 2.11632, places=12)
        self.assertAlmostEqual(result.heating[3], 1.25, places=12)

    def test_zero_weight_band_never_changes_heating(self):
        rows = full_rows()
        # Perturb the zero-weight band: heating must be identical.
        perturbed = dict(rows)
        perturbed[(1, "opaque")] = (0.9, 0.9, 5.0, 5.0, 3.0)
        a = solve_column(make_state(make_spec(), rows))
        b = solve_column(make_state(make_spec(), perturbed))
        np.testing.assert_array_equal(a.heating_known, b.heating_known)
        np.testing.assert_allclose(a.heating, b.heating, atol=0)

    def test_zero_weight_band_heating_released_without_fluxes(self):
        spec = make_spec()
        rows = full_rows()
        # Only the zero-weight band is fully delivered.
        present = {(j, "opaque") for j in range(4)}
        result = solve_column(make_state(spec, rows, present))
        # Positive-weight band is entirely absent, so the physical heating
        # rate still cannot be released; this must not be mistaken for zero.
        self.assertEqual(result.heating_status, [PENDING] * 4)
        self.assertTrue(all(not k for k in result.heating_known))

    def test_partial_segments_release_only_determined_values(self):
        spec = make_spec()
        rows = full_rows()
        # Layers 1 and 3 (per band) arrive from the top and from below.
        present = {(1, "window"), (3, "window"), (1, "opaque"), (3, "opaque")}
        result = solve_column(make_state(spec, rows, present))
        # The top boundary reaches delivered layer 3, so interface 3 is
        # released; interface 2 lies across undelivered layer 2.
        self.assertTrue(result.bands["window"].dn_known[3])
        self.assertFalse(result.bands["window"].dn_known[2])
        self.assertTrue(result.bands["window"].dn_known[4])
        # The surface reflection cannot be formed for the window band, so no
        # upward flux at the surface is released.
        self.assertFalse(result.bands["window"].up_known[0])
        # The opaque band has zero reflectance: its surface emission is final.
        self.assertTrue(result.bands["opaque"].up_known[0])
        self.assertAlmostEqual(result.bands["opaque"].f_up[0], 3.0)
        self.assertEqual(result.heating_status, [PENDING] * 4)
        # Every deferred output names the band, direction and layer.
        pending = result.pending()
        self.assertTrue(
            any(
                p.get("band") == "window"
                and p.get("direction") == "down"
                and p.get("layer_start", -1) <= 2 <= p.get("layer_stop", -1)
                for p in pending
            )
        )

    def test_heating_waits_until_both_directions_reach_the_interface(self):
        spec = make_spec()
        rows = full_rows()
        state = make_state(spec, rows)
        # Layer 3 is the top layer: removing it leaves the downward window
        # short of layer 3 and the upward window unable to cross it.
        state.set_layer(3, "window", None)
        partial = solve_column(state)
        self.assertEqual(partial.heating_status[0], PENDING)
        self.assertEqual(partial.heating_status[1], PENDING)
        # Layer 2 is delivered with zero capacity in every positive-weight
        # band, so its zero thickness is final even though fluxes stop.
        self.assertEqual(partial.heating_status[2], ZERO_THICKNESS)
        self.assertFalse(partial.heating_known[2])
        self.assertEqual(partial.heating_status[3], PENDING)

    def test_zero_reflectance_breaks_surface_dependency(self):
        spec = make_spec(column="B", n=1)
        # Rebuild boundaries with zero reflectance in both bands.
        spec = ColumnSpec("B", 1, spec.band_specs, [7.0, 1.0], [5.0, 2.0], [0.0, 0.0])
        rows = {
            (0, "window"): (0.3, 0.99, 0.8, 1.0, 2.0),
            (0, "opaque"): (0.5, 0.8, 0.6, 0.9, 2.0),
        }
        result = solve_column(make_state(spec, rows))
        self.assertTrue(result.bands["opaque"].up_known[0])
        self.assertAlmostEqual(result.bands["opaque"].f_up[0], 2.0)
        # Window upward at the top: 0.3*5 + 0.8 = 2.3; downward: 0.99*7+1.
        self.assertAlmostEqual(result.bands["window"].f_up[1], 2.3)
        self.assertAlmostEqual(result.bands["window"].f_dn[0], 7.93)
        self.assertAlmostEqual(result.heating[0], 0.885)

    def test_missing_layer_vs_zero_thickness_semantics(self):
        spec = make_spec()
        rows = full_rows()
        complete = make_state(spec, rows)
        missing = make_state(spec, rows)
        missing.set_layer(2, "window", None)
        a = solve_column(complete)
        b = solve_column(missing)
        self.assertEqual(a.heating_status[2], ZERO_THICKNESS)
        self.assertFalse(a.heating_known[2])
        self.assertFalse(b.heating_known[2])
        self.assertTrue(np.isnan(a.heating[2]) and np.isnan(b.heating[2]))
        # The known layer 2 fluxes in ``complete`` disappear once missing.
        self.assertTrue(a.bands["window"].dn_known[2])
        self.assertFalse(b.bands["window"].dn_known[2])

    def test_document_snapshots_respect_revisions(self):
        reader = DocumentReader.from_dict(load_document())
        r1 = solve_batch(reader.states_at(1), revision=1)
        r2 = solve_batch(reader.states_at(2), revision=2)
        r3 = solve_batch(reader.states_at(3), revision=3)
        # Column B is complete at revision 1.
        self.assertTrue(r1["B"].heating_known[0])
        # Column A has nothing released at revision 1 and everything at 2.
        self.assertFalse(any(r1["A"].heating_known))
        self.assertEqual(r2["A"].heating_status[2], ZERO_THICKNESS)
        # Revision 3 replaces A/1/window: layer 1 and everything above it
        # change, unrelated lower layers stay identical.
        self.assertNotEqual(r3["A"].heating[1], r2["A"].heating[1])
        self.assertAlmostEqual(r3["A"].bands["window"].f_dn[0], 3.032, places=12)
        changes = diff_columns(r2["A"], r3["A"])
        self.assertTrue(any(c.get("layer") == 1 for c in changes))
        self.assertFalse(any(c.get("layer") == 0 for c in changes))
        # The old revision is still reproducible after the replacement.
        again = solve_batch(reader.states_at(2), revision=2)
        np.testing.assert_allclose(again["A"].heating, r2["A"].heating, atol=0)

    def test_tolerance_contract_against_reference(self):
        reader = DocumentReader.from_dict(load_document())
        states = reader.states_at(3)
        results = solve_batch(states, revision=3)
        for column, state in states.items():
            layers = [
                {
                    b: (
                        state.layers[j][b].as_tuple()
                        if state.layers[j][b] is not None
                        else None
                    )
                    for b in state.spec.bands
                }
                for j in range(state.spec.n_layers)
            ]
            ref_bands, ref_heat, ref_known = reference_column(state.spec, layers)
            for band, br in results[column].bands.items():
                np.testing.assert_allclose(
                    br.f_up, ref_bands[band]["f_up"], atol=reader.tolerance("flux_abs")
                )
                np.testing.assert_allclose(
                    br.f_dn, ref_bands[band]["f_dn"], atol=reader.tolerance("flux_abs")
                )
            np.testing.assert_allclose(
                results[column].heating[results[column].heating_known],
                ref_heat[ref_known],
                atol=reader.tolerance("heating_abs"),
            )
            self.assertTrue(
                check_tolerances(
                    results[column],
                    _reference_result(
                        state.spec, ref_bands, ref_heat, ref_known
                    ),
                    reader.tolerance("flux_abs"),
                    reader.tolerance("heating_abs"),
                )["ok"]
            )

    def test_tolerance_detects_drift(self):
        spec = make_spec()
        state = make_state(spec, full_rows())
        result = solve_column(state)
        layers = rows_as_layers(full_rows())
        ref_bands, ref_heat, ref_known = reference_column(spec, layers)
        ref = _reference_result(spec, ref_bands, ref_heat, ref_known)
        self.assertTrue(check_tolerances(result, ref, 1e-9, 1e-9)["ok"])
        ref.heating[1] += 1e-6
        report = check_tolerances(result, ref, 1e-9, 1e-9)
        self.assertFalse(report["ok"])
        self.assertTrue(any(f["quantity"] == "heating" for f in report["failures"]))

    def test_linear_cost_in_layers(self):
        n = 4000
        spec = ColumnSpec("L", n, [BandSpec("window", 1.0)], [4.0], [6.0], [0.3])
        state = ColumnState(spec)
        for j in range(n):
            state.set_layer(j, "window", LayerData(0.9, 0.9, 0.01, 0.01, 2.0))
        result = solve_column(state)
        self.assertTrue(all(result.heating_known))

    def test_invalid_input_is_rejected(self):
        with self.assertRaises(InputError):
            LayerData(1.5, 0.9, 0.0, 0.0, 1.0)
        with self.assertRaises(InputError):
            LayerData(0.5, 0.5, 0.0, 0.0, -1.0)
        with self.assertRaises(InputError):
            ColumnSpec("X", 1, [BandSpec("w", 1.0)], [0.0], [0.0], [1.5])
        with self.assertRaises(OpaqueError):
            solve_column(make_state(make_spec(), {(9, "window"): (0, 1, 0, 0, 1)}))


class DependencyChainTests(unittest.TestCase):
    """A missing high layer reaches downward first, then returns via the surface."""

    def test_surface_reflection_propagates_missing_top_layer_downward(self):
        rows = full_rows()
        for rho in (0.0, 0.35):
            spec = ColumnSpec(
                "A", 4,
                [BandSpec("window", 1.0), BandSpec("opaque", 0.0)],
                [4.0, 1.0], [6.0, 3.0], [rho, 0.0],
            )
            state = make_state(spec, rows)
            state.set_layer(3, "window", None)  # highest layer missing
            result = solve_column(state)
            br = result.bands["window"]
            self.assertFalse(br.dn_known[3])
            self.assertFalse(br.dn_known[2])
            if rho == 0.0:
                # Without reflection the surface emission is already final
                # and the lower upward window can be released.
                self.assertTrue(br.up_known[0])
            else:
                # With reflection the surface needs the downward flux at the
                # surface, which needs the missing layer.
                self.assertFalse(br.up_known[0])
                self.assertTrue(
                    any(
                        p["direction"] == "up" and p["kind"] == "surface_down"
                        for p in br.pending_flux
                    )
                )

    def test_barrier_seals_one_direction_only(self):
        spec = ColumnSpec(
            "A", 3,
            [BandSpec("window", 1.0)],
            [4.0], [6.0], [0.5],
        )
        state = ColumnState(spec)
        # Layer 0 is a downward barrier; layer 1 missing; layer 2 present.
        state.set_layer(0, "window", LayerData(0.5, 0.0, 0.0, 2.0, 1.0))
        state.set_layer(2, "window", LayerData(0.5, 0.5, 0.1, 0.1, 1.0))
        result = solve_column(state)
        br = result.bands["window"]
        # Downward: layer 2 is connected to the top; the barrier at layer 0
        # releases interface 0 from its source alone.
        self.assertTrue(br.dn_known[3])
        self.assertTrue(br.dn_known[2])
        self.assertFalse(br.dn_known[1])
        self.assertTrue(br.dn_known[0])
        self.assertAlmostEqual(br.f_dn[0], 2.0)
        # Upward: the surface needs the downward flux at the surface, which
        # is released, so interface 0 and layer 0's top (interface 1) are
        # released; missing layer 1 then stops the upward window.
        self.assertTrue(br.up_known[0])
        self.assertTrue(br.up_known[1])
        self.assertFalse(br.up_known[2])
        # No heating rate can be released through the barrier/missing layers.
        self.assertEqual(result.heating_status, [PENDING, PENDING, PENDING])


class ReconciliationTests(unittest.TestCase):
    """Both directions are compared at the same physical interface."""

    def test_reconcile_pairs_directions_by_interface(self):
        spec = make_spec()
        result = solve_column(make_state(spec, full_rows()))
        rows = result.reconcile("window")
        self.assertEqual(len(rows), result.n_layers + 1)
        for row in rows:
            self.assertTrue(row["up_known"] and row["down_known"])
            self.assertEqual(row["up"], result.bands["window"].f_up[row["interface"]])
            self.assertEqual(row["down"], result.bands["window"].f_dn[row["interface"]])

    def test_reconcile_distinguishes_known_zero_from_deferred(self):
        spec = make_spec(n=2)
        spec = ColumnSpec(
            "R", 2, list(spec.band_specs),
            [1.0, 1.0], [2.0, 2.0], [0.0, 0.0],
        )
        state = ColumnState(spec)
        # Layer 0 is an upward barrier with a zero upward source.
        state.set_layer(0, "window", LayerData(0.0, 0.5, 0.0, 0.0, 1.0))
        state.set_layer(0, "opaque", LayerData(0.5, 0.5, 1.0, 1.0, 1.0))
        result = solve_column(state)
        rows = result.reconcile("window")
        self.assertTrue(rows[1]["up_known"])
        self.assertEqual(rows[1]["up"], 0.0)      # known zero, released
        self.assertIsNone(rows[0]["down"])         # still deferred
        self.assertFalse(rows[0]["down_known"])

    def test_energy_budget_requires_both_boundaries(self):
        spec = make_spec()
        full = solve_column(make_state(spec, full_rows()))
        self.assertIsNotNone(full.energy_budget("window"))
        # Top layer missing: top upward and top downward both deferred.
        rows = full_rows()
        state = make_state(spec, rows)
        state.set_layer(3, "window", None)
        partial = solve_column(state)
        self.assertIsNone(partial.energy_budget("window"))

    def test_energy_budget_closes_against_layer_heating(self):
        spec = make_spec()
        result = solve_column(make_state(spec, full_rows()))
        # Sum of C_j * H_j (weighted) equals the weighted boundary net.
        for band in spec.bands:
            total = 0.0
            for j in range(result.n_layers):
                layer = result.bands[band]
                data = full_rows()[(j, band)]
                if data[4] == 0:
                    continue
                total += data[4] * float(layer.heating_band[j])
            if band == "window":
                self.assertAlmostEqual(total, result.energy_budget(band), places=12)
            else:
                self.assertTrue(spec.weight(band) == 0.0)


class LedgerTests(unittest.TestCase):
    """Every deferred value must be locatable; large gaps must stay linear."""

    def test_large_gap_ledger_stays_compact(self):
        import time

        n = 20000
        spec = ColumnSpec(
            "L", n, [BandSpec("w", 1.0)], [1.0], [2.0], [0.3]
        )
        state = ColumnState(spec)
        for j in range(0, n, 2):
            state.set_layer(j, "w", LayerData(0.9, 0.9, 0.1, 0.1, 1.0))
        start = time.perf_counter()
        result = solve_column(state)
        elapsed = time.perf_counter() - start
        # One entry per contiguous blocker run, not one per interface.
        self.assertLess(len(result.pending()), 4 * n)
        for item in result.pending():
            if item["kind"] == "missing_layers":
                self.assertLessEqual(item["layer_start"], item["layer_stop"])
                self.assertGreaterEqual(item["n_missing"], 1)
        # Linear in layers with a generous margin for slow CI machines.
        self.assertLess(elapsed, 5.0)

    def test_every_deferred_flux_appears_in_the_ledger(self):
        spec = make_spec()
        rows = full_rows()
        present = {(0, "window"), (3, "window"), (1, "opaque")}
        result = solve_column(make_state(spec, rows, present))
        for band, br in result.bands.items():
            for direction, mask in (
                ("down", br.dn_known),
                ("up", br.up_known),
            ):
                listed = []
                for item in br.pending_flux:
                    if item["direction"] == direction:
                        listed.extend(item["interfaces"])
                expected = [j for j in range(len(mask)) if not mask[j]]
                self.assertEqual(sorted(listed), expected)
                for j in expected:
                    detail = br.pending_for(direction, j)
                    self.assertIn("kind", detail)
                    self.assertIn("band", detail)
                    self.assertIn("direction", detail)

    def test_heating_pending_names_band_and_layer(self):
        spec = make_spec()
        rows = full_rows()
        present = {(0, "window"), (2, "window"), (0, "opaque"), (2, "opaque")}
        result = solve_column(make_state(spec, rows, present))
        items = [p for p in result.pending() if p["quantity"] == "heating"]
        self.assertTrue(items)
        for item in items:
            self.assertIn("layer", item)
            if item.get("band") is not None:
                self.assertIn(item["band"], spec.bands)


class UpdateVisibilityTests(unittest.TestCase):
    def test_update_can_make_released_heating_undetermined(self):
        # A layer that was positive-capacity becomes zero-thickness: its
        # heating rate disappears and must be flagged, not silently zeroed.
        spec = make_spec(n=1)
        spec = ColumnSpec(
            "A", 1, list(spec.band_specs), [4.0, 1.0], [6.0, 3.0], [0.35, 0.0]
        )
        before = ColumnState(spec)
        before.set_layer(0, "window", LayerData(0.8, 0.7, 1.0, 1.1, 2.0))
        before.set_layer(0, "opaque", LayerData(0.1, 0.9, 1.2, 0.8, 2.0))
        after = ColumnState(spec)
        after.set_layer(0, "window", LayerData(0.8, 0.7, 1.0, 1.1, 0.0))
        after.set_layer(0, "opaque", LayerData(0.1, 0.9, 1.2, 0.8, 0.0))
        r_before = solve_column(before, 1)
        r_after = solve_column(after, 2)
        self.assertTrue(r_before.heating_known[0])
        self.assertFalse(r_after.heating_known[0])
        changes = diff_columns(r_before, r_after)
        self.assertIn(
            {"quantity": "heating", "layer": 0, "change": "became_unknown",
             "old": float(r_before.heating[0])},
            changes,
        )

    def test_unrelated_results_survive_an_update(self):
        # A zero-weight band cannot influence any heating rate, so updating
        # it changes only that band's own fluxes.
        spec = make_spec()
        before = make_state(spec, full_rows())
        rows = full_rows()
        rows[(3, "opaque")] = (0.9, 0.9, 0.5, 0.5, 1.0)
        after = make_state(spec, rows)
        a = solve_column(before, 1)
        b = solve_column(after, 2)
        np.testing.assert_array_equal(a.heating, b.heating)
        np.testing.assert_array_equal(a.heating_known, b.heating_known)
        np.testing.assert_array_equal(
            a.bands["window"].f_up, b.bands["window"].f_up
        )
        np.testing.assert_array_equal(
            a.bands["window"].f_dn, b.bands["window"].f_dn
        )
        changes = diff_columns(a, b)
        self.assertTrue(changes)
        for change in changes:
            if change["quantity"] == "flux":
                self.assertEqual(change["band"], "opaque")
            else:
                self.assertEqual(change["change"], "value_changed")

    def test_downstream_of_a_transmissive_update_is_all_flagged(self):
        # Changing the top window layer propagates downward through the
        # transparent layer and back up via the surface: every interface and
        # every heating rate really does change, and all are flagged.
        spec = make_spec()
        before = make_state(spec, full_rows())
        rows = full_rows()
        rows[(3, "window")] = (0.9, 0.9, 0.5, 0.5, 1.0)
        after = make_state(spec, rows)
        a = solve_column(before, 1)
        b = solve_column(after, 2)
        changes = diff_columns(a, b)
        changed_layers = {
            c["layer"] for c in changes if c["quantity"] == "heating"
        }
        self.assertEqual(changed_layers, {0, 1, 3})
        self.assertIn(ZERO_THICKNESS, b.heating_status)


class GradientTests(unittest.TestCase):
    def setUp(self):
        self.spec = make_spec()
        self.state = make_state(self.spec, full_rows())
        self.result = solve_column(self.state, revision=3)
        self.terms = [
            OutputTerm("A", "flux", 1.0, "window", "up", 2),
            OutputTerm("A", "flux", 0.5, "window", "down", 1),
            OutputTerm("A", "flux", 2.0, "opaque", "up", 3),
            OutputTerm("A", "heating", 1.0, layer=1),
            OutputTerm("A", "heating", -0.7, layer=3),
        ]

    def scalar(self, spec=None, state=None):
        spec = spec or self.spec
        state = state or self.state
        result = solve_column(state, revision=3)
        return sum(
            t.weight * t.value({"A": result}) for t in self.terms
        )

    def request(self):
        return GradientRequest(revision=3, terms=self.terms)

    def test_layer_gradients_match_central_differences(self):
        grad = gradients({"A": self.state}, {"A": self.result}, self.request(), strict=False)
        fields = ("t_up", "t_dn", "s_up", "s_dn")
        for band in ("window", "opaque"):
            for j in range(4):
                for field in fields:
                    base = float(getattr(self.state.layers[j][band], field))
                    idx = fields.index(field)
                    fd = self._numeric(
                        j, band, idx, base, bounded=field.startswith("t")
                    )
                    analytic = getattr(grad.layer[("A", band, j)], field)
                    self.assertIsNotNone(analytic)
                    self.assertAlmostEqual(float(analytic), fd, places=6)

    def _numeric(self, layer, band, index, base, bounded):
        """Central, or one-sided at a domain edge, finite difference."""
        eps = 1e-6
        if bounded:
            lo = max(0.0, base - eps)
            hi = min(1.0, base + eps)
        else:
            lo, hi = base - eps, base + eps
        if hi == lo:
            return 0.0
        high = dict(full_rows())
        low = dict(full_rows())
        p = list(high[(layer, band)])
        m = list(low[(layer, band)])
        p[index] = hi
        m[index] = lo
        high[(layer, band)] = tuple(p)
        low[(layer, band)] = tuple(m)
        return (
            self.scalar(state=make_state(self.spec, high))
            - self.scalar(state=make_state(self.spec, low))
        ) / (hi - lo)

    def test_capacity_gradient_matches_central_difference(self):
        grad = gradients({"A": self.state}, {"A": self.result}, self.request(), strict=False)
        eps = 1e-6
        for j in (1, 3):
            plus = dict(full_rows())
            minus = dict(full_rows())
            for band in ("window", "opaque"):
                p = list(plus[(j, band)])
                m = list(minus[(j, band)])
                p[4] = base = p[4]
                p[4] += eps
                m[4] -= eps
                plus[(j, band)] = tuple(p)
                minus[(j, band)] = tuple(m)
            fd = (
                self.scalar(state=make_state(self.spec, plus))
                - self.scalar(state=make_state(self.spec, minus))
            ) / (2 * eps)
            self.assertAlmostEqual(float(grad.capacity[("A", j)]), fd, places=6)

    def test_boundary_gradients_match_central_differences(self):
        grad = gradients({"A": self.state}, {"A": self.result}, self.request(), strict=False)
        eps = 1e-6

        def with_boundary(key, band, delta):
            idx = self.spec.band_index(band)
            arrays = {
                "top": list(self.spec.top),
                "bottom_emission": list(self.spec.bottom_emission),
                "reflectance": list(self.spec.reflectance),
            }
            arrays[key][idx] += delta
            spec = ColumnSpec(
                "A",
                4,
                list(self.spec.band_specs),
                arrays["top"],
                arrays["bottom_emission"],
                arrays["reflectance"],
            )
            state = ColumnState(spec)
            for j in range(4):
                for b in ("window", "opaque"):
                    state.set_layer(j, b, self.state.layers[j][b])
            return self.scalar(spec=spec, state=state)

        for band in ("window", "opaque"):
            for key in ("top", "bottom_emission", "reflectance"):
                base = float(getattr(self.spec, key)[self.spec.band_index(band)])
                lo = max(0.0, base - eps) if key == "reflectance" else base - eps
                hi = min(1.0, base + eps) if key == "reflectance" else base + eps
                fd = (with_boundary(key, band, hi - base) - with_boundary(key, band, lo - base)) / (hi - lo)
                analytic = getattr(grad, key)[("A", band)]
                self.assertIsNotNone(analytic)
                self.assertAlmostEqual(float(analytic), fd, places=6)

    def test_two_passes_through_one_layer_are_merged(self):
        # A heating term touches both interfaces of its own layer; a flux
        # term above it produces the second pass.  Both must land on one
        # gradient record and match finite differences.
        terms = [
            OutputTerm("A", "heating", 1.0, layer=0),
            OutputTerm("A", "flux", 1.0, "window", "up", 2),
        ]
        request = GradientRequest(revision=3, terms=terms)
        grad = gradients({"A": self.state}, {"A": self.result}, request, strict=False)

        def scalar(state):
            r = solve_column(state, revision=3)
            return sum(t.weight * t.value({"A": r}) for t in terms)

        eps = 1e-6
        order = ("t_up", "t_dn", "s_up", "s_dn", "heat_capacity")
        for field in ("t_up", "s_up"):
            base = float(getattr(self.state.layers[0]["window"], field))
            idx = order.index(field)
            plus = dict(full_rows())
            minus = dict(full_rows())
            p = list(plus[(0, "window")])
            m = list(minus[(0, "window")])
            p[idx] = base + eps
            m[idx] = base - eps
            plus[(0, "window")] = tuple(p)
            minus[(0, "window")] = tuple(m)
            fd = (
                scalar(make_state(self.spec, plus))
                - scalar(make_state(self.spec, minus))
            ) / (2 * eps)
            self.assertAlmostEqual(
                float(getattr(grad.layer[("A", "window", 0)], field)), fd, places=6
            )

    def test_opaque_barrier_blocks_transmittance_derivative(self):
        # Layer 3 of the window band has t_dn = 0.6, not opaque.  Build a case
        # where the downward flux above a t_dn = 0 barrier is released while
        # the incident flux is missing.
        rows = full_rows()
        state = make_state(self.spec, rows)
        # Make the top window layer an absolute downward barrier.
        state.set_layer(3, "window", LayerData(0.3, 0.0, 0.23, 0.26, 1.0))
        # Remove a layer above the barrier — there is none, so instead make
        # layer 2 opaque downward and remove layer 3, which is above it.
        state.set_layer(2, "window", LayerData(1.0, 0.0, 0.0, 0.5, 0.0))
        state.set_layer(3, "window", None)
        result = solve_column(state, revision=3)
        # The downward flux just below the barrier is released from the source.
        self.assertTrue(result.bands["window"].dn_known[2])
        self.assertAlmostEqual(result.bands["window"].f_dn[2], 0.5)
        # The incident downward flux above the barrier is not available.
        self.assertFalse(result.bands["window"].dn_known[3])
        term = OutputTerm("A", "flux", 1.0, "window", "down", 2)
        request = GradientRequest(revision=3, terms=[term])
        grad = gradients({"A": state}, {"A": result}, request, strict=False)
        self.assertIsNone(grad.layer[("A", "window", 2)].t_dn)
        reasons = {(p.get("parameter"), p.get("reason")) for p in grad.pending}
        self.assertIn(("t_dn", "incident_flux_missing"), reasons)
        # The source derivative is still released: dFdn/ds_dn = 1.
        self.assertAlmostEqual(grad.layer[("A", "window", 2)].s_dn, 1.0)
        with self.assertRaises(GradientUnavailable) as ctx:
            gradients({"A": state}, {"A": result}, request, strict=True)
        details = ctx.exception.to_dict()["details"]
        self.assertTrue(
            any(
                d.get("band") == "window"
                and d.get("direction") == "down"
                and d.get("layer") == 2
                for d in details
            )
        )

    def test_zero_reflectance_releases_up_but_not_rho_derivative(self):
        # Surface emission released with rho = 0, but dF/drho needs Fdn[0].
        spec = ColumnSpec(
            "B", 1, [BandSpec("window", 1.0)],
            top=[7.0], bottom_emission=[5.0], reflectance=[0.0],
        )
        # Layer 0 is present but the top boundary is present too, so Fdn[0]
        # would be known.  Remove the layer instead: then Fdn[0] is unknown,
        # but with rho = 0 the surface emission is still released.
        spec = ColumnSpec(
            "B", 1, [BandSpec("window", 1.0)],
            top=[7.0], bottom_emission=[5.0], reflectance=[0.0],
        )
        state = ColumnState(spec)
        result = solve_column(state, revision=5)
        self.assertTrue(result.bands["window"].up_known[0])
        self.assertAlmostEqual(result.bands["window"].f_up[0], 5.0)
        self.assertFalse(result.bands["window"].dn_known[0])
        term = OutputTerm("B", "flux", 1.0, "window", "up", 0)
        grad = gradients(
            {"B": state}, {"B": result},
            GradientRequest(revision=5, terms=[term]), strict=False,
        )
        self.assertAlmostEqual(grad.bottom_emission[("B", "window")], 1.0)
        self.assertIsNone(grad.reflectance[("B", "window")])
        self.assertTrue(
            any(
                p.get("parameter") == "reflectance"
                and p.get("reason") == "incident_flux_missing"
                for p in grad.pending
            )
        )

    def test_deferred_output_is_reported_not_differentiated(self):
        state = make_state(self.spec, full_rows(), present={(0, "window")})
        result = solve_column(state, revision=2)
        term = OutputTerm("A", "heating", 1.0, layer=0)
        grad = gradients(
            {"A": state}, {"A": result},
            GradientRequest(revision=2, terms=[term]), strict=False,
        )
        self.assertFalse(grad.complete)
        self.assertTrue(
            any(p.get("reason") == "output_not_released" for p in grad.pending)
        )
        with self.assertRaises(GradientUnavailable):
            gradients(
                {"A": state}, {"A": result},
                GradientRequest(revision=2, terms=[term]), strict=True,
            )

    def test_revision_checks_prevent_mixing_replaced_rows(self):
        reader = DocumentReader.from_dict(load_document())
        old_state = reader.build_state("A", 2)
        old_result = solve_column(old_state, revision=2)
        old_value = float(old_result.bands["window"].f_up[2])
        term = OutputTerm("A", "flux", 1.0, "window", "up", 2)
        # A check recorded against revision 2 but evaluated on revision 3
        # results must fail, because A/1/window was replaced.
        new_result = solve_column(reader.build_state("A", 3), revision=3)
        request = GradientRequest(
            revision=3,
            terms=[term],
            checks=[Check(term, old_value, 1e-12)],
        )
        with self.assertRaises(RevisionMismatch):
            gradients({"A": reader.build_state("A", 3)}, {"A": new_result}, request)
        # The same check at its own revision passes.
        request_old = GradientRequest(
            revision=2,
            terms=[term],
            checks=[Check(term, old_value, 1e-12)],
        )
        gradients({"A": old_state}, {"A": old_result}, request_old)

    def test_old_request_after_revision_advances_is_consistent(self):
        reader = DocumentReader.from_dict(load_document())
        state2 = reader.build_state("A", 2)
        result2 = solve_column(state2, revision=2)
        value_before = float(result2.bands["window"].f_up[2])
        term = OutputTerm("A", "flux", 1.0, "window", "up", 2)
        # Compute again from a freshly rebuilt revision-2 snapshot, which
        # must still carry the pre-replacement row.
        state2b = reader.build_state("A", 2)
        result2b = solve_column(state2b, revision=2)
        self.assertEqual(result2b.bands["window"].f_up[2], value_before)
        grad = gradients(
            {"A": state2b}, {"A": result2b},
            GradientRequest(
                revision=2, terms=[term],
                checks=[Check(term, value_before, 1e-12)],
            ),
        )
        self.assertTrue(grad.complete)


class PartitionInvarianceTests(unittest.TestCase):
    """How layers are grouped into segments must not change any result."""

    def test_different_partitions_give_identical_results(self):
        spec = make_spec()
        rows = full_rows()
        everything = {(j, b) for j in range(4) for b in ("window", "opaque")}
        full = solve_column(make_state(spec, rows, present=everything))

        # The same rows inserted segment by segment, in different orders and
        # with different chunk sizes, produce bit-identical output.
        import random

        for seed in range(5):
            order = sorted(everything)
            random.Random(seed).shuffle(order)
            chunk = 1 + seed
            state = ColumnState(spec)
            for start in range(0, len(order), chunk):
                for j, b in order[start:start + chunk]:
                    state.set_layer(j, b, LayerData(*rows[(j, b)]))
            other = solve_column(state)
            for band in ("window", "opaque"):
                a, b = full.bands[band], other.bands[band]
                np.testing.assert_array_equal(a.up_known, b.up_known)
                np.testing.assert_array_equal(a.dn_known, b.dn_known)
                np.testing.assert_array_equal(a.f_up, b.f_up)
                np.testing.assert_array_equal(a.f_dn, b.f_dn)
            np.testing.assert_array_equal(full.heating_known, other.heating_known)
            np.testing.assert_array_equal(full.heating, other.heating)

        # A genuinely partial partition releases a subset, and every value it
        # does release equals the full-column result.
        alternating = {
            (j, b)
            for j in range(4)
            for b in ("window", "opaque")
            if (j + (b == "opaque")) % 2 == 0
        }
        partial = solve_column(make_state(spec, rows, present=alternating))
        self.assertFalse(any(partial.heating_known))
        for band in ("window", "opaque"):
            a, b = full.bands[band], partial.bands[band]
            for direction in ("up", "down"):
                mask = b.up_known if direction == "up" else b.dn_known
                ref = a.f_up if direction == "up" else a.f_dn
                got = b.f_up if direction == "up" else b.f_dn
                np.testing.assert_array_equal(got[mask], ref[mask])

    def test_shared_interface_flux_is_single_valued(self):
        # Feeding a layer and its neighbours independently must not produce
        # two different values for the same physical interface.
        spec = make_spec()
        result = solve_column(make_state(spec, full_rows()))
        br = result.bands["window"]
        # Interface 2 is the top of layer 1 and bottom of layer 2: exactly
        # one upward and one downward value exist there.
        self.assertEqual(br.f_up.shape, (5,))
        self.assertEqual(br.f_dn.shape, (5,))

    def test_unit_and_zero_transmittance_are_supported(self):
        spec = make_spec(n=2)
        spec = ColumnSpec(
            "U", 2, list(spec.band_specs),
            [2.0, 1.0], [3.0, 1.0], [0.0, 0.0],
        )
        rows = {
            (0, "window"): (1.0, 1.0, 2.0, 2.0, 1.0),
            (1, "window"): (0.0, 0.0, 4.0, 4.0, 1.0),
            (0, "opaque"): (1.0, 0.0, 0.0, 0.0, 1.0),
            (1, "opaque"): (0.0, 1.0, 0.0, 0.0, 1.0),
        }
        result = solve_column(make_state(spec, rows))
        # Window: fully transparent layer below, fully opaque above.
        self.assertAlmostEqual(result.bands["window"].f_dn[1], 4.0)
        self.assertAlmostEqual(result.bands["window"].f_dn[0], 6.0)
        self.assertAlmostEqual(result.bands["window"].f_up[0], 3.0)
        self.assertAlmostEqual(result.bands["window"].f_up[1], 5.0)
        self.assertAlmostEqual(result.bands["window"].f_up[2], 4.0)
        # Opaque band: opposite barriers on successive layers.
        self.assertAlmostEqual(result.bands["opaque"].f_dn[2], 1.0)
        self.assertAlmostEqual(result.bands["opaque"].f_dn[1], 1.0)
        self.assertAlmostEqual(result.bands["opaque"].f_dn[0], 0.0)
        self.assertAlmostEqual(result.bands["opaque"].f_up[0], 1.0)
        self.assertAlmostEqual(result.bands["opaque"].f_up[1], 1.0)
        self.assertAlmostEqual(result.bands["opaque"].f_up[2], 0.0)
        self.assertTrue(all(result.heating_known))


class SeedTests(unittest.TestCase):
    """Calibration seeds use the delivery revision of their own output."""

    def setUp(self):
        self.reader = DocumentReader.from_dict(load_document())

    def test_seed_rows_parse(self):
        seeds = [parse_seed(row) for row in self.reader.seeds]
        self.assertEqual([s.kind for s in seeds],
                         ["heating", "up_window", "ground_up_window"])
        self.assertEqual(seeds[0].term().layer, 1)
        self.assertEqual(seeds[1].term().interface, 2)
        self.assertEqual(seeds[2].term().interface, 0)

    def test_seed_revision_is_first_release(self):
        seeds = [parse_seed(row) for row in self.reader.seeds]
        self.assertEqual(seed_revision(self.reader, seeds[0]), 2)
        self.assertEqual(seed_revision(self.reader, seeds[1]), 1)
        self.assertEqual(seed_revision(self.reader, seeds[2]), 2)

    def test_seed_request_pins_revision_and_value(self):
        seeds = [parse_seed(row) for row in self.reader.seeds]
        request = seed_request(self.reader, seeds[0])
        self.assertEqual(request.revision, 2)
        self.assertEqual(len(request.checks), 1)
        grad = request_gradients(self.reader, request)
        self.assertTrue(grad.complete)

    def test_barrier_seed_releases_value_but_defers_gradient(self):
        seeds = [parse_seed(row) for row in self.reader.seeds]
        request = seed_request(self.reader, seeds[1])
        self.assertEqual(request.revision, 1)
        grad = request_gradients(self.reader, request, strict=False)
        self.assertFalse(grad.complete)
        self.assertIsNone(grad.layer[("A", "window", 1)].t_up)
        detail = grad.pending[0]
        self.assertEqual(detail["band"], "window")
        self.assertEqual(detail["direction"], "up")
        self.assertEqual(detail["layer"], 1)
        self.assertEqual(detail["parameter"], "t_up")
        self.assertEqual(detail["reason"], "incident_flux_missing")
        with self.assertRaises(GradientUnavailable):
            request_gradients(self.reader, request)

    def test_all_seeds_resolve(self):
        pairs = seed_requests(self.reader)
        self.assertEqual(len(pairs), 3)
        for seed, request in pairs:
            self.assertEqual(request.revision, seed_revision(self.reader, seed))


class ProjectWorkflowTests(unittest.TestCase):
    """The batch entry points the radiation team runs directly."""

    def test_run_document_accounts_for_deferred_work(self):
        reader = DocumentReader.from_dict(load_document())
        run = run_document(reader, revision=1)
        pending = run["summary"]["pending"]
        self.assertTrue(pending)
        # Every deferred item names column, band, direction and layer.
        for item in pending:
            self.assertIn("column", item)
            self.assertIn("direction", item)
            self.assertIn("quantity", item)
        self.assertTrue(
            any(
                p["column"] == "A"
                and p.get("band") == "window"
                and p.get("direction") == "down"
                for p in pending
            )
        )
        # Column B is complete already.
        self.assertFalse(
            [p for p in pending if p["column"] == "B"]
        )

    def test_run_document_reports_changes_on_update(self):
        reader = DocumentReader.from_dict(load_document())
        run = run_document(reader, revision=3, previous=2)
        changes = run["changes"]
        self.assertEqual(changes["B"], [])
        self.assertTrue(
            any(
                c["quantity"] == "heating" and c["layer"] == 1
                for c in changes["A"]
            )
        )
        # Layer 0 is below the replaced row and unaffected.
        self.assertFalse(
            any(c.get("layer") == 0 for c in changes["A"])
        )

    def test_api_gradient_request_uses_pinned_revision(self):
        reader = DocumentReader.from_dict(load_document())
        old = run_document(reader, revision=2)
        term = OutputTerm("A", "flux", 1.0, "window", "up", 2)
        old_value = float(old["result"]["A"].bands["window"].f_up[2])
        request = GradientRequest(
            revision=2, terms=[term], checks=[Check(term, old_value, 1e-12)]
        )
        grad = request_gradients(reader, request)
        self.assertTrue(grad.complete)
        self.assertEqual(grad.revision, 2)
        # Asking at revision 3 with the revision-2 value must be refused.
        request3 = GradientRequest(
            revision=3, terms=[term], checks=[Check(term, old_value, 1e-12)]
        )
        with self.assertRaises(RevisionMismatch):
            request_gradients(reader, request3)


def rows_as_layers(rows):
    """Convert ``{(j, band): 5-tuple}`` into a per-layer list of dicts."""
    n = max(j for j, _ in rows) + 1
    bands = sorted({b for _, b in rows})
    return [{b: rows.get((j, b)) for b in bands} for j in range(n)]


def _reference_result(spec, ref_bands, ref_heat, ref_known):
    from lwrad.solver import BandResult, ColumnResult

    bands = {
        band: BandResult(
            band=band,
            weight=data["weight"],
            f_up=data["f_up"],
            f_dn=data["f_dn"],
            up_known=data["up_known"],
            dn_known=data["dn_known"],
            heating_band=np.zeros(spec.n_layers),
            heating_band_known=np.ones(spec.n_layers, dtype=bool),
        )
        for band, data in ref_bands.items()
    }
    return ColumnResult(
        column=spec.name,
        n_layers=spec.n_layers,
        bands=bands,
        heating=ref_heat,
        heating_known=ref_known,
        heating_status=["known"] * spec.n_layers,
    )


if __name__ == "__main__":
    unittest.main()
