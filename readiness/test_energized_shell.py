"""Unit and regression tests for energized-shell readiness and BTM bridging."""

from __future__ import annotations

import contextlib
import datetime
import hashlib
import io
import json
import math
import unittest
from dataclasses import replace
from decimal import localcontext

from readiness.cli import default_campus_envelope, main as cli_main
from readiness.energized_shell import (
    LEAD_TIME_BENCHMARKS,
    BtmBridgeSpec,
    DatedMetric,
    EnergizedShellAssessment,
    FabricEnvelope,
    GridMepSchedule,
    WorkloadFabricRequirements,
    default_workload_requirements,
    evaluate_energized_shell,
    qualify_fabric_for_workload,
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
            GridMepSchedule(
                silicon_delivery_weeks=150.0,
                utility_interconnection_weeks=140.0,
                lpt_transformer_weeks=120.0,
                mv_lv_switchgear_weeks=64.0,
            ),
            reference_date=REF_DATE,
        )
        self.assertEqual(res_pass.electrical_readiness_verdict, "PASS_GRID")
        self.assertEqual(res_pass.gate_decision, "PASS_GRID")
        self.assertTrue(res_pass.coherent_fabric_qualified)
        self.assertEqual(res_pass.stranded_weeks_grid_only, 0.0)

        # Case 2: 4-year utility queue strands silicon -> BTM bridge saves carrying cost -> CONDITIONAL_BTM_BRIDGE
        res_btm = evaluate_energized_shell(
            env,
            GridMepSchedule(
                silicon_delivery_weeks=70.0,
                utility_interconnection_weeks=208.0,
                lpt_transformer_weeks=140.0,
                mv_lv_switchgear_weeks=64.0,
            ),
            BtmBridgeSpec(enabled=True, deployment_weeks=78.0),
            reference_date=REF_DATE,
        )
        self.assertEqual(res_btm.electrical_readiness_verdict, "CONDITIONAL_BTM_BRIDGE")
        self.assertEqual(res_btm.gate_decision, "CONDITIONAL_BTM_BRIDGE")
        self.assertEqual(res_btm.grid_binding_constraint, "utility_interconnection")
        self.assertEqual(res_btm.btm_bridge_overlap_weeks, 130.0)
        self.assertGreater(res_btm.net_savings_with_btm_usd or 0.0, 0.0)

        # Case 3: No BTM available and switchgear/grid strands silicon past limit -> REFUSE_STRANDED
        res_ref = evaluate_energized_shell(
            env,
            GridMepSchedule(
                silicon_delivery_weeks=40.0,
                utility_interconnection_weeks=208.0,
                lpt_transformer_weeks=140.0,
                mv_lv_switchgear_weeks=80.0,
            ),
            BtmBridgeSpec(enabled=False),
            reference_date=REF_DATE,
        )
        self.assertEqual(res_ref.electrical_readiness_verdict, "REFUSE_STRANDED")
        self.assertEqual(res_ref.gate_decision, "REFUSE_STRANDED")
        self.assertGreater(res_ref.stranded_silicon_cost_usd_grid_only, 0.0)

    def test_as_mw_1_btm_overlap_timing_regimes_and_pre_delivery_charges(self) -> None:
        env = default_campus_envelope()

        # Probe 1: BTM ready BEFORE silicon arrives (60 < 100 < 130) -> only 30 overlap weeks charged at full IT load
        res_before = evaluate_energized_shell(
            env,
            GridMepSchedule(100, 130, 70, 60),
            BtmBridgeSpec(True, 60, 200, 0),
            reference_date=REF_DATE,
        )
        self.assertEqual(res_before.btm_bridge_overlap_weeks, 30.0)
        self.assertEqual(res_before.stranded_weeks_with_btm, 0.0)
        self.assertEqual(res_before.btm_pre_delivery_cost_usd, 0.0)
        self.assertAlmostEqual(res_before.btm_bridge_cost_usd or 0.0, 21_350_024.48, places=2)
        self.assertAlmostEqual(res_before.net_savings_with_btm_usd or 0.0, 24_966_283.21, places=2)
        self.assertEqual(res_before.electrical_readiness_verdict, "CONDITIONAL_BTM_BRIDGE")
        self.assertEqual(res_before.gate_decision, "CONDITIONAL_BTM_BRIDGE")

        # Separate pre-delivery standby draw and fixed obligation are charged explicitly when configured
        res_standby = evaluate_energized_shell(
            env,
            GridMepSchedule(100, 130, 70, 60),
            BtmBridgeSpec(
                True,
                60,
                200,
                0,
                pre_delivery_standby_mw=1.0,
                pre_delivery_obligation_usd=500_000.0,
            ),
            reference_date=REF_DATE,
        )
        # 40 pre-delivery weeks * 168 h * 1.0 MW * $200/MWh + $500k = $1,844,000.00
        self.assertAlmostEqual(res_standby.btm_pre_delivery_cost_usd or 0.0, 1_844_000.00, places=2)
        self.assertAlmostEqual(
            (res_standby.btm_bridge_cost_usd or 0.0) - (res_before.btm_bridge_cost_usd or 0.0),
            1_844_000.00,
            places=2,
        )

        # Probe 2: BTM ready AT silicon arrival (100 == 100 < 130) -> 30 overlap weeks, 0 pre-delivery weeks
        res_at_si = evaluate_energized_shell(
            env,
            GridMepSchedule(100, 130, 70, 60),
            BtmBridgeSpec(True, 100, 200, 0, pre_delivery_standby_mw=2.0),
            reference_date=REF_DATE,
        )
        self.assertEqual(res_at_si.btm_bridge_overlap_weeks, 30.0)
        self.assertEqual(res_at_si.stranded_weeks_with_btm, 0.0)
        self.assertEqual(res_at_si.btm_pre_delivery_cost_usd, 0.0)
        self.assertAlmostEqual(res_at_si.btm_bridge_cost_usd or 0.0, 21_350_024.48, places=2)
        self.assertEqual(res_at_si.gate_decision, "CONDITIONAL_BTM_BRIDGE")

        # Probe 3: BTM ready AFTER silicon arrival (100 < 110 < 130) -> 20 overlap weeks, 10 stranded weeks
        res_after_si = evaluate_energized_shell(
            env,
            GridMepSchedule(100, 130, 70, 60),
            BtmBridgeSpec(True, 110, 200, 0),
            reference_date=REF_DATE,
        )
        self.assertEqual(res_after_si.btm_bridge_overlap_weeks, 20.0)
        self.assertEqual(res_after_si.stranded_weeks_with_btm, 10.0)
        self.assertAlmostEqual(
            res_after_si.btm_bridge_cost_usd or 0.0,
            135.0 * res_after_si.facility_power_mw * (20.0 * 168.0),
            places=2,
        )
        self.assertEqual(res_after_si.gate_decision, "CONDITIONAL_BTM_BRIDGE")

        # Probe 4: BTM ready AT grid arrival (130 == 130) -> 0 overlap weeks, cannot recommend BTM
        res_at_grid = evaluate_energized_shell(
            env,
            GridMepSchedule(100, 130, 70, 60),
            BtmBridgeSpec(True, 130, 200, 0),
            reference_date=REF_DATE,
        )
        self.assertEqual(res_at_grid.btm_bridge_overlap_weeks, 0.0)
        self.assertEqual(res_at_grid.stranded_weeks_with_btm, 30.0)
        self.assertEqual(res_at_grid.net_savings_with_btm_usd, 0.0)
        self.assertEqual(res_at_grid.gate_decision, "REFUSE_STRANDED")

        # Probe 5: BTM ready AFTER grid arrival (150 > 130) -> 0 overlap weeks, effective stranding capped at grid
        res_after_grid = evaluate_energized_shell(
            env,
            GridMepSchedule(100, 130, 70, 60),
            BtmBridgeSpec(True, 150, 200, 0),
            reference_date=REF_DATE,
        )
        self.assertEqual(res_after_grid.btm_bridge_overlap_weeks, 0.0)
        self.assertEqual(res_after_grid.stranded_weeks_with_btm, 30.0)
        self.assertEqual(res_after_grid.gate_decision, "REFUSE_STRANDED")

    def test_as_mw_2_strict_boolean_validation_for_btm_and_single_site(self) -> None:
        env = default_campus_envelope()
        for bad_bool in ("false", "true", "", 1, 0, None):
            with self.assertRaises(ValueError):
                BtmBridgeSpec(enabled=bad_bool)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                FabricEnvelope(**{**env.__dict__, "single_coherent_site": bad_bool})  # type: ignore[arg-type]

        # Explicit False disables bridge on demo schedule -> REFUSE_STRANDED
        res_disabled = evaluate_energized_shell(
            env,
            GridMepSchedule(70, 208, 140, 64),
            BtmBridgeSpec(enabled=False),
            reference_date=REF_DATE,
        )
        self.assertEqual(res_disabled.gate_decision, "REFUSE_STRANDED")
        self.assertIsNone(res_disabled.btm_ready_weeks)
        self.assertIsNone(res_disabled.net_savings_with_btm_usd)

    def test_as_mw_3_fabric_structural_validation_and_workload_qualification_separation(self) -> None:
        env = default_campus_envelope()
        sched = GridMepSchedule(100, 101, 70, 60)

        # Non-int, bool, or out-of-range domain size & max_accelerators refused
        for bad_domain in (0.5, True, False, 0, -8, 1_000_000, 32769):
            with self.assertRaises(ValueError):
                evaluate_energized_shell(
                    FabricEnvelope(
                        **{**env.__dict__, "scale_up_domain_size": DatedMetric(bad_domain, "bad", "2026-06-01")}  # type: ignore[arg-type]
                    ),
                    sched,
                    reference_date=REF_DATE,
                )
        for bad_max in (16384.5, True, 0):
            with self.assertRaises(ValueError):
                evaluate_energized_shell(
                    FabricEnvelope(
                        **{**env.__dict__, "max_accelerators_per_fabric": DatedMetric(bad_max, "bad", "2026-06-01")}  # type: ignore[arg-type]
                    ),
                    sched,
                    reference_date=REF_DATE,
                )

        # Invalid failure_domains refused
        for bad_fd in ((), (None,), (" ",), ("substation-a", ""), ["substation-a"]):
            with self.assertRaises(ValueError):
                evaluate_energized_shell(
                    FabricEnvelope(**{**env.__dict__, "failure_domains": bad_fd}),  # type: ignore[arg-type]
                    sched,
                    reference_date=REF_DATE,
                )

        # 1e-9 Gbps scale-out fails coherent fabric qualification while preserving standalone electrical verdict
        unqual_scale_out = FabricEnvelope(
            **{**env.__dict__, "scale_out_bw_gbps": DatedMetric(1e-9, "tiny link", "2026-06-01")}
        )
        res_unqual = evaluate_energized_shell(unqual_scale_out, sched, reference_date=REF_DATE)
        self.assertEqual(res_unqual.electrical_readiness_verdict, "PASS_GRID")
        self.assertFalse(res_unqual.coherent_fabric_qualified)
        self.assertEqual(res_unqual.gate_decision, "REFUSE_UNQUALIFIED_FABRIC")
        self.assertIsNone(res_unqual.conditional_useful_accelerators_per_mw)
        self.assertIsNone(res_unqual.conditional_goodput_proxy)
        self.assertTrue(any("scale_out_bw_gbps" in f for f in res_unqual.fabric_qualification_failures))

        # Scale-up bandwidth and checkpoint bandwidth below workload minima are also refused as unqualified
        unqual_scale_up = FabricEnvelope(
            **{**env.__dict__, "scale_up_bw_gbps_unidir": DatedMetric(100.0, "weak scale-up", "2026-06-01")}
        )
        res_su = evaluate_energized_shell(unqual_scale_up, sched, reference_date=REF_DATE)
        self.assertFalse(res_su.coherent_fabric_qualified)
        self.assertEqual(res_su.gate_decision, "REFUSE_UNQUALIFIED_FABRIC")
        self.assertIsNone(res_su.conditional_useful_accelerators_per_mw)

        unqual_ckpt = FabricEnvelope(
            **{**env.__dict__, "checkpoint_bw_gbps": DatedMetric(10.0, "weak checkpoint", "2026-06-01")}
        )
        res_ck = evaluate_energized_shell(unqual_ckpt, sched, reference_date=REF_DATE)
        self.assertFalse(res_ck.coherent_fabric_qualified)
        self.assertEqual(res_ck.gate_decision, "REFUSE_UNQUALIFIED_FABRIC")
        self.assertIsNone(res_ck.conditional_useful_accelerators_per_mw)

        # Custom relaxed workload allows explicit re-qualification
        relaxed = WorkloadFabricRequirements(
            workload_id="relaxed-inference",
            min_scale_up_domain_size=default_workload_requirements().min_scale_up_domain_size,
            min_scale_up_bw_gbps_unidir=DatedMetric(50.0, "low scale-up min", "2026-06-01"),
            min_scale_out_bw_gbps=default_workload_requirements().min_scale_out_bw_gbps,
            max_scale_out_oversubscription=default_workload_requirements().max_scale_out_oversubscription,
            min_checkpoint_bw_gbps=default_workload_requirements().min_checkpoint_bw_gbps,
        )
        qual_ok = qualify_fabric_for_workload(unqual_scale_up, requirements=relaxed, reference_date=REF_DATE)
        self.assertTrue(qual_ok.qualified)

    def test_as_mw_4_canonical_dates_allowed_evidence_classes_and_input_identity(self) -> None:
        env = default_campus_envelope()
        sched = GridMepSchedule(100, 101, 70, 60)

        # Reject non-canonical ISO week dates and invalid date formats
        for bad_date in ("2026-W23-1", "20260601", "2026-6-1", "2027-01-01", "not-a-date", 20260601):
            with self.assertRaises(ValueError):
                evaluate_energized_shell(
                    FabricEnvelope(
                        **{**env.__dict__, "scale_up_domain_size": DatedMetric(72, "test", bad_date, "EXTERNAL")}  # type: ignore[arg-type]
                    ),
                    sched,
                    reference_date=REF_DATE,
                )

        # Reject empty or disallowed evidence classes
        for bad_ev in ("", " ", "UNKNOWN", "external", None):
            with self.assertRaises(ValueError):
                evaluate_energized_shell(
                    FabricEnvelope(
                        **{**env.__dict__, "scale_up_domain_size": DatedMetric(72, "test", "2026-06-01", bad_ev)}  # type: ignore[arg-type]
                    ),
                    sched,
                    reference_date=REF_DATE,
                )

        # Verdict report carries complete dated assumptions_snapshot, schedule, pricing, reference_date & input_digest
        r_a = evaluate_energized_shell(env, GridMepSchedule(100, 101, 70, 60, grid_energy_usd_per_mwh=65.0), reference_date=REF_DATE)
        r_b = evaluate_energized_shell(env, GridMepSchedule(100, 101, 70, 60, grid_energy_usd_per_mwh=75.0), reference_date=REF_DATE)
        d_a = r_a.to_dict()
        d_b = r_b.to_dict()

        self.assertEqual(d_a["reference_date"], "2026-12-26")
        self.assertEqual(len(d_a["input_digest"]), 64)
        self.assertNotEqual(d_a["input_digest"], d_b["input_digest"])
        self.assertEqual(d_a["pricing"]["grid_energy_usd_per_mwh"], 65.0)
        self.assertEqual(d_b["pricing"]["grid_energy_usd_per_mwh"], 75.0)
        self.assertEqual(d_a["schedule"]["utility_interconnection_weeks"], 101.0)
        self.assertEqual(
            d_a["assumptions_snapshot"]["fabric_envelope"]["scale_up_domain_size"]["as_of"],
            "2026-01-15",
        )
        self.assertIn("instantaneous_accelerator_equivalents_per_facility_mw", d_a["capacity_metric_units"])
        self.assertIn("accelerator-hours", d_a["capacity_metric_units"])

        # Reject non-canonical dates and invalid evidence classes on schedule and BTM specs too
        with self.assertRaises(ValueError):
            evaluate_energized_shell(env, GridMepSchedule(100, 101, 70, 60, as_of="2026-W23-1"), reference_date=REF_DATE)
        with self.assertRaises(ValueError):
            evaluate_energized_shell(env, GridMepSchedule(100, 101, 70, 60, evidence_class=""), reference_date=REF_DATE)
        with self.assertRaises(ValueError):
            evaluate_energized_shell(
                env, sched, BtmBridgeSpec(enabled=True, as_of="2026-W23-1"), reference_date=REF_DATE
            )
        with self.assertRaises(ValueError):
            evaluate_energized_shell(
                env, sched, BtmBridgeSpec(enabled=True, evidence_class=""), reference_date=REF_DATE
            )

        # Strict JSON round-trip (allow_nan=False)
        parsed = json.loads(r_a.to_json())
        self.assertEqual(parsed["input_digest"], d_a["input_digest"])

        # Distinct BTM presence (None vs disabled) yields distinct input_digest
        r_btm_off = evaluate_energized_shell(env, sched, BtmBridgeSpec(enabled=False), reference_date=REF_DATE)
        self.assertNotEqual(r_a.input_digest, r_btm_off.input_digest)

    def test_oversubscribed_fabric_lowers_conditional_useful_accelerators_per_mw(self) -> None:
        nb = default_campus_envelope(16384)
        ov = FabricEnvelope(
            **{**nb.__dict__, "scale_out_oversubscription": DatedMetric(4.0, "4:1 oversubscribed", "2026-06-01")}
        )
        sched = GridMepSchedule(150.0, 140.0, 120.0, 64.0)
        r_nb = evaluate_energized_shell(nb, sched, reference_date=REF_DATE)
        r_ov = evaluate_energized_shell(ov, sched, reference_date=REF_DATE)
        self.assertIsNotNone(r_nb.conditional_useful_accelerators_per_mw)
        self.assertIsNotNone(r_ov.conditional_useful_accelerators_per_mw)
        self.assertLess(
            r_ov.conditional_useful_accelerators_per_mw or 0.0,
            r_nb.conditional_useful_accelerators_per_mw or 0.0,
        )

    def test_cli_demo_exits_zero_and_emits_strict_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["demo"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["gate_decision"], "CONDITIONAL_BTM_BRIDGE")
        self.assertEqual(payload["electrical_readiness_verdict"], "CONDITIONAL_BTM_BRIDGE")
        self.assertTrue(payload["coherent_fabric_qualified"])
        self.assertEqual(len(payload["input_digest"]), 64)
        # Re-serialize strictly with allow_nan=False to verify no NaN/Infinity leaked
        json.dumps(payload, allow_nan=False)

    def test_switchgear_binding_blocks_btm_bridge_and_caps_btm_readiness(self) -> None:
        env = default_campus_envelope()

        # Switchgear binding grid cannot be bridged by BTM because BTM still requires MV/LV switchgear
        res_swg_grid = evaluate_energized_shell(
            env,
            GridMepSchedule(
                silicon_delivery_weeks=40.0,
                utility_interconnection_weeks=60.0,
                lpt_transformer_weeks=70.0,
                mv_lv_switchgear_weeks=120.0,
            ),
            BtmBridgeSpec(
                enabled=True,
                deployment_weeks=50.0,
                btm_energy_usd_per_mwh=200.0,
                bridge_capex_usd_per_mw=0.0,
            ),
            reference_date=REF_DATE,
        )
        self.assertEqual(res_swg_grid.grid_binding_constraint, "mv_lv_switchgear")
        self.assertEqual(res_swg_grid.grid_ready_weeks, 120.0)
        self.assertEqual(res_swg_grid.btm_ready_weeks, 120.0)
        self.assertEqual(res_swg_grid.btm_bridge_overlap_weeks, 0.0)
        self.assertEqual(res_swg_grid.stranded_weeks_grid_only, 80.0)
        self.assertEqual(res_swg_grid.stranded_weeks_with_btm, 80.0)
        self.assertEqual(res_swg_grid.net_savings_with_btm_usd, 0.0)
        self.assertEqual(res_swg_grid.electrical_readiness_verdict, "REFUSE_STRANDED")
        self.assertEqual(res_swg_grid.gate_decision, "REFUSE_STRANDED")
        json.dumps(json.loads(res_swg_grid.to_json()), allow_nan=False)

        # When utility binds grid but switchgear exceeds BTM deployment, switchgear governs BTM readiness
        res_swg_btm = evaluate_energized_shell(
            env,
            GridMepSchedule(
                silicon_delivery_weeks=70.0,
                utility_interconnection_weeks=150.0,
                lpt_transformer_weeks=90.0,
                mv_lv_switchgear_weeks=110.0,
                max_tolerable_stranded_weeks=45.0,
            ),
            BtmBridgeSpec(
                enabled=True,
                deployment_weeks=60.0,
                btm_energy_usd_per_mwh=200.0,
                bridge_capex_usd_per_mw=0.0,
            ),
            reference_date=REF_DATE,
        )
        self.assertEqual(res_swg_btm.grid_binding_constraint, "utility_interconnection")
        self.assertEqual(res_swg_btm.btm_ready_weeks, 110.0)
        self.assertEqual(res_swg_btm.btm_bridge_overlap_weeks, 40.0)
        self.assertEqual(res_swg_btm.stranded_weeks_with_btm, 40.0)
        self.assertGreater(res_swg_btm.net_savings_with_btm_usd or 0.0, 0.0)
        self.assertEqual(res_swg_btm.electrical_readiness_verdict, "CONDITIONAL_BTM_BRIDGE")
        self.assertEqual(res_swg_btm.gate_decision, "CONDITIONAL_BTM_BRIDGE")
        json.dumps(json.loads(res_swg_btm.to_json()), allow_nan=False)

    def test_extreme_finite_inputs_overflow_effectively_zero_power_and_strict_serialization(self) -> None:
        env = default_campus_envelope()

        # Extreme capex_usd_per_accelerator overflowing carry/savings must raise ValueError before verdict
        with self.assertRaises(ValueError):
            evaluate_energized_shell(
                env,
                GridMepSchedule(100, 130, 70, 60, capex_usd_per_accelerator=1e308),
                BtmBridgeSpec(True, 60, 200, 0),
                reference_date=REF_DATE,
            )
        # Carry overflow must also be refused on PASS_GRID schedules (even when stranded_grid == 0)
        with self.assertRaises(ValueError):
            evaluate_energized_shell(
                env,
                GridMepSchedule(150, 130, 70, 60, capex_usd_per_accelerator=1e308),
                reference_date=REF_DATE,
            )
        with self.assertRaises(ValueError):
            evaluate_energized_shell(
                env,
                GridMepSchedule(100, 130, 70, 60, annual_financing_carry_rate=1e308),
                BtmBridgeSpec(True, 60, 200, 0),
                reference_date=REF_DATE,
            )

        # Tiny or huge it_kw_per_accelerator yielding zero serialized power, inf proxy, or NaN
        for extreme_kw in (1e-320, 1e-8, 1e308):
            bad_env = FabricEnvelope(
                **{**env.__dict__, "it_kw_per_accelerator": DatedMetric(extreme_kw, "extreme", "2026-06-01")}
            )
            with self.assertRaises(ValueError):
                validate_fabric_envelope(bad_env, REF_DATE)
            with self.assertRaises(ValueError):
                evaluate_energized_shell(
                    bad_env,
                    GridMepSchedule(100, 130, 70, 60),
                    BtmBridgeSpec(True, 60, 200, 0),
                    reference_date=REF_DATE,
                )
            # Refused even when the fabric fails workload qualification
            bad_unqual_env = FabricEnvelope(
                **{**bad_env.__dict__, "scale_out_bw_gbps": DatedMetric(1e-9, "tiny link", "2026-06-01")}
            )
            with self.assertRaises(ValueError):
                evaluate_energized_shell(
                    bad_unqual_env,
                    GridMepSchedule(100, 101, 70, 60),
                    reference_date=REF_DATE,
                )

        # Single accelerator with 1e308 kW has finite facility_mw but proxy rounds to 0.0 -> refused
        single_huge_kw = FabricEnvelope(
            **{
                **env.__dict__,
                "accelerators": 1,
                "it_kw_per_accelerator": DatedMetric(1e308, "extreme", "2026-06-01"),
            }
        )
        single_worker = replace(
            default_workload_requirements(),
            min_scale_up_domain_size=DatedMetric(1, "Single device workload", "2026-06-01"),
        )
        with self.assertRaisesRegex(ValueError, "conditional_useful_accelerators_per_mw"):
            evaluate_energized_shell(
                single_huge_kw,
                GridMepSchedule(100, 101, 70, 60),
                reference_date=REF_DATE,
                workload_requirements=single_worker,
            )

        # Power overflow via pue or overhead fraction
        with self.assertRaises(ValueError):
            evaluate_energized_shell(
                FabricEnvelope(**{**env.__dict__, "pue": DatedMetric(1e308, "extreme", "2026-06-01")}),
                GridMepSchedule(100, 101, 70, 60),
                reference_date=REF_DATE,
            )
        with self.assertRaises(ValueError):
            evaluate_energized_shell(
                FabricEnvelope(
                    **{
                        **env.__dict__,
                        "network_storage_overhead_fraction": DatedMetric(1e308, "extreme", "2026-06-01"),
                    }
                ),
                GridMepSchedule(100, 101, 70, 60),
                reference_date=REF_DATE,
            )

        # Intermediate arithmetic overflows in BTM energy, capex, standby, pre-delivery hours, and stranding
        with self.assertRaises(ValueError):
            evaluate_energized_shell(
                env,
                GridMepSchedule(100, 130, 70, 60),
                BtmBridgeSpec(True, 60, btm_energy_usd_per_mwh=1e308, bridge_capex_usd_per_mw=0),
                reference_date=REF_DATE,
            )
        with self.assertRaises(ValueError):
            evaluate_energized_shell(
                env,
                GridMepSchedule(100, 130, 70, 60),
                BtmBridgeSpec(True, 130, btm_energy_usd_per_mwh=1e308, bridge_capex_usd_per_mw=0),
                reference_date=REF_DATE,
            )
        with self.assertRaises(ValueError):
            evaluate_energized_shell(
                env,
                GridMepSchedule(100, 130, 70, 60),
                BtmBridgeSpec(True, 60, 200, bridge_capex_usd_per_mw=1e308),
                reference_date=REF_DATE,
            )
        with self.assertRaises(ValueError):
            evaluate_energized_shell(
                env,
                GridMepSchedule(100, 130, 70, 60),
                BtmBridgeSpec(True, 60, 200, 0, pre_delivery_standby_mw=1e308),
                reference_date=REF_DATE,
            )
        with self.assertRaises(ValueError):
            evaluate_energized_shell(
                env,
                GridMepSchedule(1e308, 1e308, 70, 60),
                BtmBridgeSpec(True, 60, 200, 0),
                reference_date=REF_DATE,
            )
        with self.assertRaises(ValueError):
            evaluate_energized_shell(
                env,
                GridMepSchedule(100, 1e308, 70, 60),
                reference_date=REF_DATE,
            )

        # Oversized integers (> float range) must raise ValueError rather than OverflowError
        big_int = 10**400
        with self.assertRaises(ValueError):
            validate_fabric_envelope(
                FabricEnvelope(
                    **{
                        **env.__dict__,
                        "accelerators": big_int,
                        "max_accelerators_per_fabric": DatedMetric(big_int, "huge", "2026-06-01"),
                    }
                ),
                REF_DATE,
            )
        with self.assertRaises(ValueError):
            validate_fabric_envelope(
                FabricEnvelope(
                    **{**env.__dict__, "it_kw_per_accelerator": DatedMetric(big_int, "huge", "2026-06-01")}
                ),
                REF_DATE,
            )
        with self.assertRaises(ValueError):
            evaluate_energized_shell(
                env,
                GridMepSchedule(100, 130, 70, 60, capex_usd_per_accelerator=big_int),
                reference_date=REF_DATE,
            )
        with self.assertRaises(ValueError):
            evaluate_energized_shell(
                env,
                GridMepSchedule(100, 130, 70, 60),
                BtmBridgeSpec(True, 60, btm_energy_usd_per_mwh=big_int, bridge_capex_usd_per_mw=0),
                reference_date=REF_DATE,
            )

        # Normal bridge and large non-overflowing finite inputs remain valid and strictly JSON-serializable
        res_normal = evaluate_energized_shell(
            env,
            GridMepSchedule(100, 130, 70, 60),
            BtmBridgeSpec(True, 60, 200, 0),
            reference_date=REF_DATE,
        )
        self.assertEqual(res_normal.gate_decision, "CONDITIONAL_BTM_BRIDGE")
        self.assertAlmostEqual(res_normal.net_savings_with_btm_usd or 0.0, 24_966_283.21, places=2)
        json.dumps(json.loads(res_normal.to_json()), allow_nan=False)

        res_large_valid = evaluate_energized_shell(
            env,
            GridMepSchedule(100, 130, 70, 60, capex_usd_per_accelerator=1e12),
            BtmBridgeSpec(True, 60, 200, 0),
            reference_date=REF_DATE,
        )
        self.assertEqual(res_large_valid.gate_decision, "CONDITIONAL_BTM_BRIDGE")
        self.assertTrue(math.isfinite(res_large_valid.stranded_silicon_cost_usd_grid_only))
        self.assertTrue(math.isfinite(res_large_valid.net_savings_with_btm_usd or math.nan))
        json.dumps(json.loads(res_large_valid.to_json()), allow_nan=False)

        # Direct EnergizedShellAssessment construction also refuses non-finite or effectively zero fields
        with self.assertRaises(ValueError):
            EnergizedShellAssessment(**{**res_normal.__dict__, "net_savings_with_btm_usd": math.inf})
        with self.assertRaises(ValueError):
            EnergizedShellAssessment(**{**res_normal.__dict__, "facility_power_mw": 1e-10})


class TestReadinessBoundaries(unittest.TestCase):
    def setUp(self) -> None:
        self.env = default_campus_envelope()
        self.schedule = GridMepSchedule(100, 130, 70, 60)

    def test_remaining_wait_can_disqualify_a_profitable_bridge(self) -> None:
        schedule = GridMepSchedule(50, 208, 140, 64)
        late = evaluate_energized_shell(self.env, schedule, BtmBridgeSpec(), REF_DATE)
        self.assertEqual(late.gate_decision, "REFUSE_STRANDED")
        self.assertEqual(late.to_dict()["net_savings_with_btm_usd"], 122_508_437.09)
        self.assertIn("Remaining wait with bridge 28 wk exceeds the limit of 26.0 wk", late.gate_reason)
        self.assertNotIn("No positive net savings", late.gate_reason)
        on_time = evaluate_energized_shell(
            self.env, replace(schedule, silicon_delivery_weeks=52), BtmBridgeSpec(), REF_DATE
        )
        self.assertEqual(on_time.stranded_weeks_with_btm, 26)
        self.assertEqual(on_time.gate_decision, "CONDITIONAL_BTM_BRIDGE")

    def test_savings_must_be_strictly_positive(self) -> None:
        # 30 weeks avoided at $1 per accelerator-week. Match the grid tariff and set capex to zero.
        schedule = replace(self.schedule, annual_financing_carry_rate=0.52, capex_usd_per_accelerator=100)
        for savings in (-1, -0.001, 0, 0.001, 1):
            with self.subTest(savings=savings):
                btm = BtmBridgeSpec(True, 100, 65, 0, pre_delivery_obligation_usd=30 * 16384 - savings)
                result = evaluate_energized_shell(self.env, schedule, btm, REF_DATE)
                self.assertAlmostEqual(result.net_savings_with_btm_usd, savings)
                self.assertAlmostEqual(result.to_dict()["net_savings_with_btm_usd"], savings)
                if 0 < abs(savings) < 0.005:
                    self.assertIn(f"{savings} USD", result.gate_reason)
                self.assertEqual(result.stranded_weeks_with_btm, 0)
                self.assertEqual(result.gate_decision, "CONDITIONAL_BTM_BRIDGE" if savings > 0 else "REFUSE_STRANDED")
                self.assertEqual("No positive net savings" in result.gate_reason, savings <= 0)
                self.assertNotIn("Remaining wait", result.gate_reason)

    def test_all_failed_conditions_survive_combined_refusal(self) -> None:
        result = evaluate_energized_shell(
            default_campus_envelope(7), self.schedule, BtmBridgeSpec(True, 130, 115, 0), REF_DATE
        )
        self.assertEqual(result.electrical_readiness_verdict, "REFUSE_STRANDED")
        self.assertEqual(result.gate_decision, "REFUSE_UNQUALIFIED_FABRIC")
        for failure in ("accelerators (7)", "No compute overlap", "Remaining wait", "No positive net savings"):
            self.assertIn(failure, result.gate_reason)

    def test_cheaper_bridge_energy_cannot_create_a_credit_at_break_even(self) -> None:
        # A tenth of a week at $1 per accelerator-week exactly meets the obligation.
        schedule = replace(
            self.schedule, utility_interconnection_weeks=130.1, max_tolerable_stranded_weeks=30,
            annual_financing_carry_rate=0.52, capex_usd_per_accelerator=100,
        )
        obligation = self.env.accelerators / 10
        for price in (65, 40):
            with self.subTest(price=price):
                bridge = BtmBridgeSpec(True, 130, price, 0, pre_delivery_obligation_usd=obligation)
                result = evaluate_energized_shell(self.env, schedule, bridge, REF_DATE)
                self.assertEqual(result.btm_bridge_overlap_weeks, 0.1)
                self.assertEqual(result.btm_bridge_cost_usd, obligation)
                self.assertEqual(result.net_savings_with_btm_usd, 0)
                self.assertEqual(result.gate_decision, "REFUSE_STRANDED")

    def test_carry_rate_is_a_positive_fraction_without_percent_conversion(self) -> None:
        # One year of waiting on $100 per accelerator.
        def assess(rate):
            schedule = GridMepSchedule(100, 152, 70, 60, annual_financing_carry_rate=rate,
                                       capex_usd_per_accelerator=100)
            return evaluate_energized_shell(self.env, schedule, reference_date=REF_DATE)

        for invalid in (-0.01, 0):
            with self.assertRaisesRegex(ValueError, "annual_financing_carry_rate"):
                assess(invalid)
        for rate, cost in ((0.14, 14), (1, 100), (14, 1400)):
            self.assertAlmostEqual(assess(rate).stranded_silicon_cost_usd_grid_only, cost * self.env.accelerators)

    def test_grid_limit_is_inclusive_and_reports_optional_savings(self) -> None:
        schedule = GridMepSchedule(100, 126, 70, 60)
        result = evaluate_energized_shell(self.env, schedule, BtmBridgeSpec(True, 100, 115, 0), REF_DATE)
        self.assertEqual(result.gate_decision, "PASS_GRID")
        self.assertEqual(result.schedule["max_tolerable_stranded_weeks"], 26)
        self.assertIn("40,140,800.00 USD", result.gate_reason)
        self.assertIn("33,287,705.72 USD", result.gate_reason)
        for grid in (126.04, math.nextafter(126, math.inf)):
            with self.subTest(grid=grid):
                late = evaluate_energized_shell(
                    self.env, replace(schedule, utility_interconnection_weeks=grid), reference_date=REF_DATE
                )
                self.assertEqual(late.gate_decision, "REFUSE_STRANDED")
                self.assertGreater(late.to_dict()["stranded_weeks_grid_only"], 26)
                self.assertIn("No enabled bridge", late.gate_reason)
                self.assertIn("26.04 wk" if grid == 126.04 else "26.00000000000001 wk", late.gate_reason)

    def test_decimal_waits_at_the_inclusive_limit_for_grid_and_bridge(self) -> None:
        # Form each date independently to avoid adding a float error to the inputs.
        for tenths in range(400, 1600):
            delivery, ready = tenths / 10, (tenths + 260) / 10
            with self.subTest(delivery=delivery, ready=ready):
                schedule = GridMepSchedule(delivery, ready, 60, 40)
                grid = evaluate_energized_shell(self.env, schedule, reference_date=REF_DATE)
                self.assertEqual(grid.stranded_weeks_grid_only, 26)
                self.assertEqual(grid.gate_decision, "PASS_GRID")
                bridge = evaluate_energized_shell(
                    self.env, replace(schedule, utility_interconnection_weeks=300),
                    BtmBridgeSpec(deployment_weeks=ready), REF_DATE,
                )
                self.assertEqual(bridge.stranded_weeks_with_btm, 26)
                self.assertEqual(bridge.gate_decision, "CONDITIONAL_BTM_BRIDGE")

    def test_first_float_above_limit_still_refused_with_low_caller_precision(self) -> None:
        ready = math.nextafter(126, math.inf)
        with localcontext(prec=2):
            grid = evaluate_energized_shell(
                self.env, replace(self.schedule, utility_interconnection_weeks=ready), reference_date=REF_DATE
            )
            bridge = evaluate_energized_shell(self.env, self.schedule, BtmBridgeSpec(True, ready, 65, 0), REF_DATE)
        for result in (grid, bridge):
            self.assertEqual(result.gate_decision, "REFUSE_STRANDED")
            self.assertIn("26.00000000000001 wk", result.gate_reason)
        self.assertGreater(bridge.net_savings_with_btm_usd, 0)
        self.assertIn("Remaining wait with bridge", bridge.gate_reason)

    def test_lpt_limits_grid_and_standby_duration(self) -> None:
        schedule = GridMepSchedule(150, 100, 130, 60)
        bridge = BtmBridgeSpec(True, 60, 200, 1_000_000, pre_delivery_standby_mw=1)
        result = evaluate_energized_shell(self.env, schedule, bridge, REF_DATE)
        self.assertEqual(result.grid_binding_constraint, "lpt_transformer")
        self.assertEqual(result.grid_ready_weeks, 130)
        self.assertEqual(result.btm_bridge_overlap_weeks, 0)
        standby = (130 - 60) * 168 * 200
        self.assertEqual(result.btm_pre_delivery_cost_usd, standby)
        self.assertAlmostEqual(result.btm_bridge_cost_usd, 31.3786368 * 1_000_000 + standby)

    def test_minimum_domain_holds_for_both_allocation_and_fabric(self) -> None:
        for count, domain in ((1, 72), (4, 72), (7, 72), (8, 8), (16384, 7), (32768, 32768)):
            with self.subTest(count=count, domain=domain):
                env = replace(self.env, accelerators=count,
                              scale_up_domain_size=replace(self.env.scale_up_domain_size, value=domain))
                result = evaluate_energized_shell(env, GridMepSchedule(150, 140, 120, 64), reference_date=REF_DATE)
                self.assertEqual(result.electrical_readiness_verdict, "PASS_GRID")
                if min(count, domain) < 8:
                    self.assertEqual(result.gate_decision, "REFUSE_UNQUALIFIED_FABRIC")
                    self.assertIsNone(result.conditional_useful_accelerators_per_mw)
                    self.assertIsNone(result.conditional_goodput_proxy)
                    self.assertIn("accelerators" if count < 8 else "scale_up_domain_size", result.gate_reason)
                else:
                    self.assertEqual(result.gate_decision, "PASS_GRID")
                    self.assertTrue(result.coherent_fabric_qualified)

    def test_oversubscription_boundary_and_proxy_per_facility_mw(self) -> None:
        env = replace(
            self.env,
            scale_out_oversubscription=replace(self.env.scale_out_oversubscription, value=4),
            scale_out_bw_gbps=replace(self.env.scale_out_bw_gbps, value=200),
        )
        result = evaluate_energized_shell(env, self.schedule, reference_date=REF_DATE)
        fraction = 0.90 / (1 + 0.12 * 3) - 0.1
        self.assertAlmostEqual(result.conditional_goodput_proxy, fraction)
        self.assertAlmostEqual(result.conditional_useful_accelerators_per_mw, 16384 * fraction / 31.3786368)
        coefficients = result.assumptions_snapshot["capacity_proxy"]
        self.assertEqual(coefficients["evidence_class"], "ASSUMPTION")
        self.assertEqual(coefficients["as_of"], REF_DATE.isoformat())
        self.assertTrue(coefficients["source"])
        self.assertEqual(coefficients["reference_gbps"], 400)
        self.assertEqual(coefficients["shortfall_divisor_gbps"], 2000)
        ratio = math.nextafter(4, math.inf)
        over = replace(env, scale_out_oversubscription=replace(env.scale_out_oversubscription, value=ratio))
        bad = qualify_fabric_for_workload(over, reference_date=REF_DATE)
        self.assertFalse(bad.qualified)
        self.assertIn(f"scale_out_oversubscription ({ratio}:1)", bad.failures[0])

    def test_tariff_financing_capex_and_bridge_sources_stay_separate(self) -> None:
        schedule = replace(self.schedule, source="signed utility tariff", as_of="2026-02-02", evidence_class="EXTERNAL")
        btm = BtmBridgeSpec(True, 60, 109, 950_000, pre_delivery_obligation_usd=4321,
                            source="vendor guess", as_of="2026-03-31")
        report = evaluate_energized_shell(self.env, schedule, btm, REF_DATE).to_dict()
        grid = report["pricing"]
        provenance = grid["provenance"]
        bridge = report["schedule"]["btm"]
        for key in ("source", "as_of", "evidence_class"):
            self.assertNotIn(key, grid)
            self.assertEqual(provenance["grid_energy_usd_per_mwh"][key], getattr(schedule, key))
            self.assertEqual(bridge[key], getattr(btm, key))
        for key, expected in (("annual_financing_carry_rate", 0.14), ("capex_usd_per_accelerator", 35_000)):
            self.assertEqual(grid[key], expected)
            self.assertEqual(provenance[key]["evidence_class"], "ASSUMPTION")
            self.assertEqual(provenance[key]["as_of"], "2026-06-01")
            self.assertNotEqual(provenance[key]["source"], schedule.source)
        for key in ("btm_energy_usd_per_mwh", "bridge_capex_usd_per_mw", "pre_delivery_obligation_usd"):
            self.assertNotIn(key, grid)
            self.assertEqual(bridge[key], getattr(btm, key))
        self.assertNotIn("grid_energy_usd_per_mwh", bridge)
        for entry in LEAD_TIME_BENCHMARKS.values():
            self.assertEqual(entry["evidence_class"], "ASSUMPTION")
            self.assertIn("planning assumption", entry["source"])

    def test_price_evidence_is_validated_and_bound_to_the_digest(self) -> None:
        def assess(schedule):
            return evaluate_energized_shell(self.env, schedule, BtmBridgeSpec(), REF_DATE)

        base = assess(self.schedule)
        for prefix, price in (
            ("", "grid_energy_usd_per_mwh"),
            ("financing_", "annual_financing_carry_rate"),
            ("capex_", "capex_usd_per_accelerator"),
        ):
            for field, valid, invalid in (
                ("source", "synthetic quote", " "),
                ("as_of", "2026-03-01", "2026-W23-1"),
                ("as_of", "2026-12-26", "2026-12-27"),
                ("evidence_class", "EXTERNAL", "unknown"),
            ):
                name = prefix + field
                with self.subTest(name=name, invalid=invalid):
                    with self.assertRaises(ValueError):
                        assess(replace(self.schedule, **{name: invalid}))
                    result = assess(replace(self.schedule, **{name: valid}))
                    self.assertEqual(result.pricing["provenance"][price][field], valid)
                    self.assertNotEqual(result.input_digest, base.input_digest)
                    self.assertEqual(result.net_savings_with_btm_usd, base.net_savings_with_btm_usd)
                    self.assertEqual(
                        result.stranded_silicon_cost_usd_grid_only, base.stranded_silicon_cost_usd_grid_only
                    )
                    self.assertEqual(result.gate_decision, base.gate_decision)

    def test_price_inputs_replay_from_report(self) -> None:
        schedule = replace(
            self.schedule, financing_source="financing plan", financing_as_of="2026-05-01",
            financing_evidence_class="SIMULATED", capex_source="equipment quote",
            capex_as_of="2026-04-01", capex_evidence_class="EXTERNAL",
        )
        result = evaluate_energized_shell(self.env, schedule, reference_date=REF_DATE)
        report = json.loads(result.to_json())
        inputs = report["schedule"]
        self.assertIsNone(inputs.pop("btm"))
        prices = report["pricing"]
        provenance = prices.pop("provenance")
        inputs.update(prices)
        for prefix, price in (("financing", "annual_financing_carry_rate"), ("capex", "capex_usd_per_accelerator")):
            inputs.update({f"{prefix}_{key}": value for key, value in provenance[price].items()})
        reconstructed = GridMepSchedule(**inputs)
        self.assertEqual(reconstructed, schedule)
        replay = evaluate_energized_shell(self.env, reconstructed, reference_date=REF_DATE)
        self.assertEqual(replay.input_digest, result.input_digest)

    def test_exported_snapshot_mutations_do_not_change_the_assessment(self) -> None:
        result = evaluate_energized_shell(self.env, self.schedule, BtmBridgeSpec(), REF_DATE)
        original_json = result.to_json()
        report = result.to_dict()
        report["pricing"]["provenance"]["capex_usd_per_accelerator"]["source"] = "edited"
        report["schedule"]["btm"]["enabled"] = False
        report["assumptions_snapshot"]["fabric_envelope"]["failure_domains"].clear()
        report["assumptions_snapshot"]["capacity_proxy"]["base_fraction"] = 0
        self.assertEqual(result.to_json(), original_json)
        self.assertEqual(result.to_dict(), json.loads(original_json))

    def test_disabled_bridge_has_no_active_assumptions_in_a_historical_run(self) -> None:
        ref = datetime.date(2025, 12, 1)

        def historical(record):
            return replace(record, **{
                key: replace(value, as_of=ref.isoformat())
                for key, value in vars(record).items() if isinstance(value, DatedMetric)
            })

        schedule = replace(
            self.schedule, as_of=ref.isoformat(), financing_as_of=ref.isoformat(), capex_as_of=ref.isoformat()
        )
        env, req = historical(self.env), historical(default_workload_requirements())
        result = evaluate_energized_shell(env, schedule, BtmBridgeSpec(enabled=False), ref, req)
        self.assertEqual(result.schedule["btm"], {"enabled": False})
        self.assertIn("No enabled bridge", result.gate_reason)
        with self.assertRaisesRegex(ValueError, "btm.as_of"):
            evaluate_energized_shell(env, schedule, BtmBridgeSpec(), ref, req)

    def test_digest_replays_effective_inputs_and_normalizes_equal_metrics(self) -> None:
        def assess(overhead, schedule=self.schedule):
            metric = replace(self.env.network_storage_overhead_fraction, value=overhead)
            env = replace(self.env, network_storage_overhead_fraction=metric)
            return evaluate_energized_shell(env, schedule, reference_date=REF_DATE)

        result = assess(1)
        self.assertAlmostEqual(assess(0).it_load_mw * 2, result.it_load_mw)
        self.assertEqual(result.input_digest, assess(1.0).input_digest)
        self.assertNotEqual(result.input_digest, assess(0.14).input_digest)
        self.assertNotEqual(result.input_digest, assess(1, replace(self.schedule, lpt_transformer_weeks=71)).input_digest)
        report = json.loads(result.to_json())
        inputs = {k: report[k] for k in ("reference_date", "assumptions_snapshot", "schedule", "pricing")}
        encoded = json.dumps(inputs, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        self.assertEqual(result.input_digest, hashlib.sha256(encoded).hexdigest())
        for invalid in (math.nextafter(0, -math.inf), 14, math.nextafter(1, math.inf)):
            with self.assertRaisesRegex(ValueError, "network_storage_overhead_fraction"):
                assess(invalid)


if __name__ == "__main__":
    unittest.main()
