"""Energized-Shell Delivery Readiness, Long-Lead MEP & BTM Microgrid Bridging Engine.

Models the physical critical path from utility interconnection and long-lead electrical
equipment (Large Power Transformers, MV/LV switchgear) to energized coherent-cluster capacity,
quantifying stranded-silicon carrying cost, behind-the-meter (BTM) microgrid bridging
break-even, and useful accelerator-hours per energized MW.

All outputs are explicitly labelled `SIMULATED`; lead-time ranges carry dated `ASSUMPTION`
provenance derived from public 2025-2026 grid and electrical-supply studies.
"""

from __future__ import annotations

import datetime
import json
import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

LEAD_TIME_BENCHMARKS: Dict[str, Dict[str, Any]] = {
    "utility_interconnection_weeks": {
        "range": [156, 338],
        "default": 208,
        "evidence_class": "ASSUMPTION",
        "as_of": "2026-06-01",
        "source": "Public RTO/ISO transmission queue duration range (3.0 to 6.5 years).",
    },
    "lpt_transformer_weeks": {
        "range": [120, 168],
        "default": 140,
        "evidence_class": "ASSUMPTION",
        "as_of": "2026-06-01",
        "source": "Public GOES / substation Large Power Transformer delivery range (120 to 160+ weeks).",
    },
    "mv_lv_switchgear_weeks": {
        "range": [40, 84],
        "default": 64,
        "evidence_class": "ASSUMPTION",
        "as_of": "2026-06-01",
        "source": "Public medium- and low-voltage high-amperage switchgear factory lead-time range.",
    },
    "btm_microgrid_deployment_weeks": {
        "range": [52, 104],
        "default": 78,
        "evidence_class": "ASSUMPTION",
        "as_of": "2026-06-01",
        "source": "Public behind-the-meter modular gas/BESS bridging deployment range.",
    },
}


def _finite_pos(name: str, val: Any, allow_zero: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    if allow_zero:
        if val < 0:
            raise ValueError(f"{name} must be >= 0, got {val!r}")
    else:
        if val <= 0:
            raise ValueError(f"{name} must be > 0, got {val!r}")
    return float(val)


def _check_date(label: str, as_of: str, ref: Optional[datetime.date] = None) -> None:
    if not isinstance(as_of, str) or len(as_of) != 10:
        raise ValueError(f"{label}.as_of must be YYYY-MM-DD, got {as_of!r}")
    parsed = datetime.date.fromisoformat(as_of)
    today = ref or datetime.date.today()
    if parsed > today:
        raise ValueError(f"{label}.as_of ({as_of}) is dated in the future relative to {today.isoformat()}")


@dataclass(frozen=True)
class DatedMetric:
    value: float
    source: str
    as_of: str
    evidence_class: str = "ASSUMPTION"


@dataclass(frozen=True)
class FabricEnvelope:
    """Single-site coherent-cluster fabric envelope (fabric-qualification/v1 aligned)."""

    fabric_id: str
    single_coherent_site: bool
    accelerators: int
    max_accelerators_per_fabric: DatedMetric
    scale_up_domain_size: DatedMetric
    scale_out_bw_gbps: DatedMetric
    scale_out_oversubscription: DatedMetric
    it_kw_per_accelerator: DatedMetric
    pue: DatedMetric
    network_storage_overhead_fraction: DatedMetric
    failure_domains: Tuple[str, ...]


@dataclass(frozen=True)
class GridMepSchedule:
    """Critical-path electrical readiness schedule in weeks from project start."""

    silicon_delivery_weeks: float
    utility_interconnection_weeks: float
    lpt_transformer_weeks: float
    mv_lv_switchgear_weeks: float
    grid_energy_usd_per_mwh: float = 65.0
    annual_financing_carry_rate: float = 0.14  # debt service + depreciation carry on stranded hardware
    capex_usd_per_accelerator: float = 35_000.0
    max_tolerable_stranded_weeks: float = 26.0


@dataclass(frozen=True)
class BtmBridgeSpec:
    """Optional behind-the-meter (BTM) microgrid + BESS bridging configuration."""

    enabled: bool = True
    deployment_weeks: float = 78.0
    btm_energy_usd_per_mwh: float = 115.0
    bridge_capex_usd_per_mw: float = 1_400_000.0


def validate_fabric_envelope(env: FabricEnvelope, reference_date: Optional[datetime.date] = None) -> None:
    """Fail-closed coherent-cluster fabric gate: refuses multi-site pooling & undated specs."""
    if not env.fabric_id or not env.fabric_id.strip():
        raise ValueError("fabric_id must be non-empty")
    if env.single_coherent_site is not True:
        raise ValueError("Refused: multi-site inventory cannot be combined into one coherent fabric")
    if not env.failure_domains or any(not str(d).strip() for d in env.failure_domains):
        raise ValueError("Refused: failure_domains must be non-empty")
    if isinstance(env.accelerators, bool) or not isinstance(env.accelerators, int) or env.accelerators <= 0:
        raise ValueError("accelerators must be a positive integer")

    for label, dm in (
        ("max_accelerators_per_fabric", env.max_accelerators_per_fabric),
        ("scale_up_domain_size", env.scale_up_domain_size),
        ("scale_out_bw_gbps", env.scale_out_bw_gbps),
        ("scale_out_oversubscription", env.scale_out_oversubscription),
        ("it_kw_per_accelerator", env.it_kw_per_accelerator),
        ("pue", env.pue),
        ("network_storage_overhead_fraction", env.network_storage_overhead_fraction),
    ):
        if not isinstance(dm, DatedMetric) or not dm.source.strip():
            raise ValueError(f"Refused: {label} requires DatedMetric with non-empty source")
        _check_date(label, dm.as_of, ref=reference_date)
        _finite_pos(label, dm.value, allow_zero=(label == "network_storage_overhead_fraction"))

    if env.pue.value < 1.0:
        raise ValueError("pue must be >= 1.0")
    if env.scale_out_oversubscription.value < 1.0:
        raise ValueError("scale_out_oversubscription must be >= 1.0")
    if env.accelerators > int(env.max_accelerators_per_fabric.value):
        raise ValueError(
            f"Refused: {env.accelerators} accelerators exceeds single-fabric ceiling "
            f"{int(env.max_accelerators_per_fabric.value)}"
        )


@dataclass(frozen=True)
class EnergizedShellAssessment:
    """Decision record quantifying energized-MW timing, stranded silicon cost, and BTM bridging."""

    fabric_id: str
    accelerators: int
    it_load_mw: float
    facility_power_mw: float
    useful_goodput_factor: float
    useful_accelerators_per_facility_mw: float
    grid_ready_weeks: float
    grid_binding_constraint: str
    stranded_weeks_grid_only: float
    stranded_silicon_cost_usd_grid_only: float
    btm_ready_weeks: Optional[float]
    stranded_weeks_with_btm: Optional[float]
    btm_bridge_cost_usd: Optional[float]
    net_savings_with_btm_usd: Optional[float]
    gate_decision: str  # PASS_GRID | CONDITIONAL_BTM_BRIDGE | REFUSE_STRANDED
    gate_reason: str
    evidence_class: str = "SIMULATED"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": "energized-shell-readiness/v1",
            "evidence_class": self.evidence_class,
            "fabric_id": self.fabric_id,
            "accelerators": self.accelerators,
            "it_load_mw": round(self.it_load_mw, 3),
            "facility_power_mw": round(self.facility_power_mw, 3),
            "useful_goodput_factor": round(self.useful_goodput_factor, 4),
            "useful_accelerators_per_facility_mw": round(self.useful_accelerators_per_facility_mw, 2),
            "grid_ready_weeks": round(self.grid_ready_weeks, 1),
            "grid_binding_constraint": self.grid_binding_constraint,
            "stranded_weeks_grid_only": round(self.stranded_weeks_grid_only, 1),
            "stranded_silicon_cost_usd_grid_only": round(self.stranded_silicon_cost_usd_grid_only, 2),
            "btm_ready_weeks": round(self.btm_ready_weeks, 1) if self.btm_ready_weeks is not None else None,
            "stranded_weeks_with_btm": round(self.stranded_weeks_with_btm, 1) if self.stranded_weeks_with_btm is not None else None,
            "btm_bridge_cost_usd": round(self.btm_bridge_cost_usd, 2) if self.btm_bridge_cost_usd is not None else None,
            "net_savings_with_btm_usd": round(self.net_savings_with_btm_usd, 2) if self.net_savings_with_btm_usd is not None else None,
            "gate_decision": self.gate_decision,
            "gate_reason": self.gate_reason,
        }


def evaluate_energized_shell(
    env: FabricEnvelope,
    schedule: GridMepSchedule,
    btm: Optional[BtmBridgeSpec] = None,
    reference_date: Optional[datetime.date] = None,
) -> EnergizedShellAssessment:
    """Compute critical-path energized MW, stranded-silicon carry cost, and BTM bridging gate."""
    validate_fabric_envelope(env, reference_date=reference_date)
    si_wk = _finite_pos("silicon_delivery_weeks", schedule.silicon_delivery_weeks, allow_zero=True)
    util_wk = _finite_pos("utility_interconnection_weeks", schedule.utility_interconnection_weeks)
    lpt_wk = _finite_pos("lpt_transformer_weeks", schedule.lpt_transformer_weeks)
    swg_wk = _finite_pos("mv_lv_switchgear_weeks", schedule.mv_lv_switchgear_weeks)
    grid_mwh = _finite_pos("grid_energy_usd_per_mwh", schedule.grid_energy_usd_per_mwh)
    carry_rate = _finite_pos("annual_financing_carry_rate", schedule.annual_financing_carry_rate)
    capex_acc = _finite_pos("capex_usd_per_accelerator", schedule.capex_usd_per_accelerator)
    max_strand = _finite_pos("max_tolerable_stranded_weeks", schedule.max_tolerable_stranded_weeks, allow_zero=True)

    # Power conversion: IT load includes accelerators + network/storage overhead; facility MW multiplies by PUE
    it_mw = (env.accelerators * env.it_kw_per_accelerator.value * (1.0 + env.network_storage_overhead_fraction.value)) / 1000.0
    facility_mw = it_mw * env.pue.value

    # Coherent-cluster goodput discount driven by scale-out oversubscription & bandwidth
    oversub = env.scale_out_oversubscription.value
    bw_pen = max(0.0, (400.0 - env.scale_out_bw_gbps.value) / 2000.0)
    goodput = max(0.25, min(0.95, (0.90 / (1.0 + 0.12 * (oversub - 1.0))) - bw_pen))
    useful_acc_per_mw = (env.accelerators * goodput) / facility_mw

    # Grid-only critical path across utility queue, LPT transformers, and switchgear
    grid_components = {
        "utility_interconnection": util_wk,
        "lpt_transformer": lpt_wk,
        "mv_lv_switchgear": swg_wk,
    }
    grid_binding = max(grid_components, key=lambda k: grid_components[k])
    grid_ready = grid_components[grid_binding]
    stranded_grid = max(0.0, grid_ready - si_wk)

    total_silicon_capex = env.accelerators * capex_acc
    weekly_carry_usd = total_silicon_capex * (carry_rate / 52.0)
    stranded_cost_grid = stranded_grid * weekly_carry_usd

    btm_ready: Optional[float] = None
    stranded_btm: Optional[float] = None
    btm_cost: Optional[float] = None
    net_savings: Optional[float] = None

    if btm is not None and btm.enabled:
        dep_wk = _finite_pos("btm.deployment_weeks", btm.deployment_weeks)
        btm_mwh = _finite_pos("btm.btm_energy_usd_per_mwh", btm.btm_energy_usd_per_mwh)
        btm_capex_mw = _finite_pos("btm.bridge_capex_usd_per_mw", btm.bridge_capex_usd_per_mw, allow_zero=True)

        # BTM still requires MV/LV switchgear inside the building envelope
        btm_ready = max(dep_wk, swg_wk)
        stranded_btm = max(0.0, btm_ready - si_wk)
        bridge_weeks = max(0.0, grid_ready - btm_ready)
        energy_premium = max(0.0, btm_mwh - grid_mwh) * facility_mw * (bridge_weeks * 168.0)
        btm_cost = (facility_mw * btm_capex_mw) + energy_premium
        avoided_stranded_cost = (stranded_grid - stranded_btm) * weekly_carry_usd
        net_savings = avoided_stranded_cost - btm_cost

    # Deterministic pre-commitment delivery gate
    if stranded_grid <= max_strand:
        decision = "PASS_GRID"
        reason = f"Grid-only energized-shell delay ({stranded_grid:.1f} wk) is within limit ({max_strand:.1f} wk)."
    elif (
        btm_ready is not None
        and stranded_btm is not None
        and net_savings is not None
        and stranded_btm <= max_strand
        and net_savings > 0
    ):
        decision = "CONDITIONAL_BTM_BRIDGE"
        reason = (
            f"Grid-only strands silicon for {stranded_grid:.1f} wk ({grid_binding}); "
            f"BTM microgrid bridge cuts stranding to {stranded_btm:.1f} wk with positive net savings."
        )
    else:
        decision = "REFUSE_STRANDED"
        reason = (
            f"Refused: binding electrical bottleneck '{grid_binding}' strands {env.accelerators} accelerators "
            f"for {stranded_grid:.1f} wk (limit {max_strand:.1f} wk) without an economically viable bridge."
        )

    return EnergizedShellAssessment(
        fabric_id=env.fabric_id,
        accelerators=env.accelerators,
        it_load_mw=it_mw,
        facility_power_mw=facility_mw,
        useful_goodput_factor=goodput,
        useful_accelerators_per_facility_mw=useful_acc_per_mw,
        grid_ready_weeks=grid_ready,
        grid_binding_constraint=grid_binding,
        stranded_weeks_grid_only=stranded_grid,
        stranded_silicon_cost_usd_grid_only=stranded_cost_grid,
        btm_ready_weeks=btm_ready,
        stranded_weeks_with_btm=stranded_btm,
        btm_bridge_cost_usd=btm_cost,
        net_savings_with_btm_usd=net_savings,
        gate_decision=decision,
        gate_reason=reason,
    )
