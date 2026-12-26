"""Unit and boundary tests for energized-shell readiness and BTM bridging."""

from __future__ import annotations

import datetime
import math
import unittest

from readiness.cli import default_campus_envelope, main as cli_main
from readiness.energized_shell import (
    BtmBridgeSpec,
    DatedMetric,
    FabricEnvelope,
    GridMepSchedule,
    evaluate_energized_shell,
    validate_fabric_envelope,
)

REF_DATE = datetime.date(2026, 12, 26)


class TestEnergizedShellReadiness(unittest.TestCase):
    def test_refuses_multi_site_over_ceiling_and_invalid_inputs(self) -> None:
        env = default_campus_envelope()
        with self.assertRaises(ValueError):
            validate_fabric_envelope(FabricEnvelope(**{**env.__dict__, "single_coherent_site": False}), REF_DATE)
        with self.assertRaises(ValueError):
            validate_fabric_envelope(FabricEnvelope(**{**env.__dict__, "accelerators": 100_000}), REF_DATE)
        with self.assertRaises(ValueError):
            validate_fabric_envelope(
                FabricEnvelope(**{**env.__dict__, "pue": DatedMetric(0.9, "impossible", "2026-06-01")}), REF_DATE
            )
        with self.assertRaises(ValueError):
            evaluate_energized_shell(
                env,
                GridMepSchedule(70.0, math.nan, 140.0, 64.0),
                reference_date=REF_DATE,
            )

    def test_gate_distinguishes_pass_grid_conditional_btm_and_refuse_stranded(self) -> None:
        env = default_campus_envelope(16384)

        # Case 1: Grid ready before silicon arrives -> PASS_GRID
        res_pass = evaluate_energized_shell(
            env,
            GridMepSchedule(silicon_delivery_weeks=150.0, utility_interconnection_weeks=140.0, lpt_transformer_weeks=120.0, mv_lv_switchgear_weeks=64.0),
            reference_date=REF_DATE,
        )
        self.assertEqual(res_pass.gate_decision, "PASS_GRID")
        self.assertEqual(res_pass.stranded_weeks_grid_only, 0.0)

        # Case 2: 4-year utility queue strands silicon -> BTM bridge saves carrying cost -> CONDITIONAL_BTM_BRIDGE
        res_btm = evaluate_energized_shell(
            env,
            GridMepSchedule(silicon_delivery_weeks=70.0, utility_interconnection_weeks=208.0, lpt_transformer_weeks=140.0, mv_lv_switchgear_weeks=64.0),
            BtmBridgeSpec(enabled=True, deployment_weeks=78.0),
            reference_date=REF_DATE,
        )
        self.assertEqual(res_btm.gate_decision, "CONDITIONAL_BTM_BRIDGE")
        self.assertEqual(res_btm.grid_binding_constraint, "utility_interconnection")
        self.assertGreater(res_btm.net_savings_with_btm_usd or 0.0, 0.0)

        # Case 3: No BTM available and switchgear/grid strands silicon past limit -> REFUSE_STRANDED
        res_ref = evaluate_energized_shell(
            env,
            GridMepSchedule(silicon_delivery_weeks=40.0, utility_interconnection_weeks=208.0, lpt_transformer_weeks=140.0, mv_lv_switchgear_weeks=80.0),
            BtmBridgeSpec(enabled=False),
            reference_date=REF_DATE,
        )
        self.assertEqual(res_ref.gate_decision, "REFUSE_STRANDED")
        self.assertGreater(res_ref.stranded_silicon_cost_usd_grid_only, 0.0)

    def test_oversubscribed_fabric_lowers_useful_accelerators_per_mw(self) -> None:
        nb = default_campus_envelope(16384)
        ov = FabricEnvelope(
            **{**nb.__dict__, "scale_out_oversubscription": DatedMetric(4.0, "4:1 oversubscribed", "2026-06-01")}
        )
        sched = GridMepSchedule(150.0, 140.0, 120.0, 64.0)
        r_nb = evaluate_energized_shell(nb, sched, reference_date=REF_DATE)
        r_ov = evaluate_energized_shell(ov, sched, reference_date=REF_DATE)
        self.assertLess(r_ov.useful_accelerators_per_facility_mw, r_nb.useful_accelerators_per_facility_mw)

    def test_cli_demo_exits_zero(self) -> None:
        self.assertEqual(cli_main(["demo"]), 0)


if __name__ == "__main__":
    unittest.main()
