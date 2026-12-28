"""Energized-Shell Delivery Readiness, Long-Lead MEP & BTM Microgrid Bridging Engine.

Models the physical critical path from utility interconnection and long-lead electrical
equipment (Large Power Transformers, MV/LV switchgear) to energized single-site
coherent-cluster capacity, quantifying stranded-silicon financing carry cost,
behind-the-meter (BTM) microgrid bridging break-even, and conditional instantaneous
accelerator-equivalents per facility MW (explicitly separated from time-integrated
accelerator-hours and from standalone electrical readiness).

All model outputs are explicitly labelled `SIMULATED`; input parameters carry canonical
`YYYY-MM-DD` dated provenance and allowed evidence classes (`EXTERNAL`, `ASSUMPTION`,
`SIMULATED`, `EMULATED-MEASURED`).
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import re
from copy import deepcopy
from dataclasses import asdict, dataclass
from decimal import Context, Decimal
from typing import Any, Dict, FrozenSet, Optional, Tuple, Union

ALLOWED_EVIDENCE_CLASSES: FrozenSet[str] = frozenset(
    {"EXTERNAL", "ASSUMPTION", "SIMULATED", "EMULATED-MEASURED"}
)

_CANONICAL_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

CAPACITY_METRIC_UNITS = (
    "instantaneous_accelerator_equivalents_per_facility_mw "
    "(conditional electrical-and-fabric proxy; distinct from time-integrated accelerator-hours)"
)

LEAD_TIME_BENCHMARKS: Dict[str, Dict[str, Any]] = {
    "utility_interconnection_weeks": {
        "range": [156, 338],
        "default": 208,
        "evidence_class": "ASSUMPTION",
        "as_of": "2026-06-01",
        "source": "Illustrative planning assumption for utility interconnection.",
    },
    "lpt_transformer_weeks": {
        "range": [120, 168],
        "default": 140,
        "evidence_class": "ASSUMPTION",
        "as_of": "2026-06-01",
        "source": "Illustrative planning assumption for large power transformer delivery.",
    },
    "mv_lv_switchgear_weeks": {
        "range": [40, 84],
        "default": 64,
        "evidence_class": "ASSUMPTION",
        "as_of": "2026-06-01",
        "source": "Illustrative planning assumption for MV/LV switchgear delivery.",
    },
    "btm_microgrid_deployment_weeks": {
        "range": [52, 104],
        "default": 78,
        "evidence_class": "ASSUMPTION",
        "as_of": "2026-06-01",
        "source": "Illustrative planning assumption for BTM deployment.",
    },
}


def _strict_bool(name: str, val: Any) -> bool:
    if type(val) is not bool:
        raise ValueError(f"{name} must be a bool, got {val!r}")
    return val


def _positive_int(name: str, val: Any) -> int:
    if type(val) is not int or val < 1:
        raise ValueError(f"{name} must be a positive integer (int >= 1), got {val!r}")
    try:
        fval = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds finite float range, got {val!r}") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} exceeds finite float range, got {val!r}")
    return val


def _finite_pos(name: str, val: Any, allow_zero: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    try:
        fval = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds finite float range, got {val!r}") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    if allow_zero:
        if fval < 0.0:
            raise ValueError(f"{name} must be >= 0, got {val!r}")
    else:
        if fval <= 0.0:
            raise ValueError(f"{name} must be > 0, got {val!r}")
    return fval


def _require_finite(name: str, val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Refused: {name} must be a finite number, got {val!r}")
    try:
        fval = float(val)
    except OverflowError as exc:
        raise ValueError(f"Refused: {name} exceeds finite float range, got {val!r}") from exc
    if not math.isfinite(fval):
        raise ValueError(f"Refused: {name} must be finite, got {val!r}")
    return fval


def _require_finite_nonneg(name: str, val: Any) -> float:
    fval = _require_finite(name, val)
    if fval < 0.0:
        raise ValueError(f"Refused: {name} must be finite and >= 0, got {val!r}")
    return fval


def _require_positive_serialized(name: str, val: Any, ndigits: int) -> float:
    fval = _require_finite(name, val)
    if fval <= 0.0:
        raise ValueError(f"Refused: {name} must be finite and > 0, got {val!r}")
    rounded = round(fval, ndigits)
    if not math.isfinite(rounded) or rounded <= 0.0:
        raise ValueError(
            f"Refused: {name} ({fval!r}) is non-positive or non-finite in serialized output "
            f"(round(..., {ndigits}) == {rounded!r})"
        )
    return fval


def _resolve_reference_date(reference_date: Optional[datetime.date]) -> datetime.date:
    if reference_date is None:
        return datetime.date.today()
    if type(reference_date) is not datetime.date:
        raise ValueError(f"reference_date must be a datetime.date, got {reference_date!r}")
    return reference_date


def _check_date(label: str, as_of: Any, ref: Optional[datetime.date] = None) -> str:
    if type(as_of) is not str or not _CANONICAL_DATE_RE.fullmatch(as_of):
        raise ValueError(f"{label}.as_of must be canonical YYYY-MM-DD, got {as_of!r}")
    parsed = datetime.date.fromisoformat(as_of)
    today = _resolve_reference_date(ref)
    if parsed > today:
        raise ValueError(f"{label}.as_of ({as_of}) is dated in the future relative to {today.isoformat()}")
    return as_of


def _check_evidence_class(label: str, evidence_class: Any) -> str:
    if type(evidence_class) is not str or evidence_class not in ALLOWED_EVIDENCE_CLASSES:
        allowed = ", ".join(sorted(ALLOWED_EVIDENCE_CLASSES))
        raise ValueError(f"{label}.evidence_class must be one of {{{allowed}}}, got {evidence_class!r}")
    return evidence_class


def _check_non_empty_str(label: str, value: Any) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{label} must be a non-empty string, got {value!r}")
    return value


def _provenance(
    label: str, source: str, as_of: str, evidence_class: str, ref: datetime.date
) -> Dict[str, str]:
    return {
        "source": _check_non_empty_str(f"{label}.source", source),
        "as_of": _check_date(label, as_of, ref=ref),
        "evidence_class": _check_evidence_class(label, evidence_class),
    }


@dataclass(frozen=True)
class DatedMetric:
    value: Union[int, float]
    source: str
    as_of: str
    evidence_class: str = "ASSUMPTION"

    def to_dict(self) -> Dict[str, Any]:
        # Canonicalize 1 and 1.0 without rounding large integer counts through float.
        val = self.value
        if isinstance(val, float) and val.is_integer():
            val = int(val)
        return {
            "value": val,
            "source": self.source,
            "as_of": self.as_of,
            "evidence_class": self.evidence_class,
        }


def _validate_dated_metric(
    label: str,
    dm: Any,
    *,
    ref: datetime.date,
    require_int: bool = False,
    allow_zero: bool = False,
) -> Union[int, float]:
    if not isinstance(dm, DatedMetric):
        raise ValueError(f"Refused: {label} requires a DatedMetric instance, got {dm!r}")
    _check_non_empty_str(f"{label}.source", dm.source)
    _check_date(label, dm.as_of, ref=ref)
    _check_evidence_class(label, dm.evidence_class)
    if require_int:
        return _positive_int(label, dm.value)
    return _finite_pos(label, dm.value, allow_zero=allow_zero)


@dataclass(frozen=True)
class FabricEnvelope:
    """Single-site coherent-cluster fabric envelope (fabric-qualification/v1 aligned)."""

    fabric_id: str
    single_coherent_site: bool
    accelerators: int
    max_accelerators_per_fabric: DatedMetric
    scale_up_domain_size: DatedMetric
    scale_up_bw_gbps_unidir: DatedMetric
    scale_out_bw_gbps: DatedMetric
    scale_out_oversubscription: DatedMetric
    checkpoint_bw_gbps: DatedMetric
    it_kw_per_accelerator: DatedMetric
    pue: DatedMetric
    network_storage_overhead_fraction: DatedMetric
    failure_domains: Tuple[str, ...]

    def __post_init__(self) -> None:
        _strict_bool("single_coherent_site", self.single_coherent_site)


@dataclass(frozen=True)
class WorkloadFabricRequirements:
    """Explicit single-fabric minimum thresholds required to qualify a coherent workload."""

    workload_id: str
    min_scale_up_domain_size: DatedMetric
    min_scale_up_bw_gbps_unidir: DatedMetric
    min_scale_out_bw_gbps: DatedMetric
    max_scale_out_oversubscription: DatedMetric
    min_checkpoint_bw_gbps: DatedMetric


def default_workload_requirements() -> WorkloadFabricRequirements:
    """Baseline coherent distributed-training fabric minima (dated planning assumption)."""
    return WorkloadFabricRequirements(
        workload_id="coherent-training-baseline",
        min_scale_up_domain_size=DatedMetric(
            8,
            "Minimum tensor-parallel intra-node/rack scale-up domain size (8 accelerators)",
            "2026-06-01",
            "ASSUMPTION",
        ),
        min_scale_up_bw_gbps_unidir=DatedMetric(
            1600.0,
            "Minimum unidirectional per-accelerator scale-up bandwidth (200 GB/s = 1600 Gbit/s)",
            "2026-06-01",
            "ASSUMPTION",
        ),
        min_scale_out_bw_gbps=DatedMetric(
            200.0,
            "Minimum per-accelerator scale-out NIC bandwidth for coherent collective traffic (200 Gbit/s)",
            "2026-06-01",
            "ASSUMPTION",
        ),
        max_scale_out_oversubscription=DatedMetric(
            4.0,
            "Maximum tolerable scale-out fabric oversubscription ratio (4:1)",
            "2026-06-01",
            "ASSUMPTION",
        ),
        min_checkpoint_bw_gbps=DatedMetric(
            400.0,
            "Minimum aggregate cluster checkpoint storage fabric bandwidth (50 GB/s = 400 Gbit/s)",
            "2026-06-01",
            "ASSUMPTION",
        ),
    )


@dataclass(frozen=True)
class FabricQualificationResult:
    """Typed single-fabric workload qualification verdict."""

    qualified: bool
    workload_id: str
    failures: Tuple[str, ...]
    evidence_class: str = "SIMULATED"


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
    as_of: str = "2026-06-01"
    source: str = "Grid/MEP lead-time and energy-pricing planning assumption"
    evidence_class: str = "ASSUMPTION"
    financing_source: str = "Annual financing carry rate planning assumption"
    financing_as_of: str = "2026-06-01"
    financing_evidence_class: str = "ASSUMPTION"
    capex_source: str = "Accelerator purchase cost planning assumption"
    capex_as_of: str = "2026-06-01"
    capex_evidence_class: str = "ASSUMPTION"


@dataclass(frozen=True)
class BtmBridgeSpec:
    """Optional behind-the-meter (BTM) microgrid + BESS bridging configuration."""

    enabled: bool = True
    deployment_weeks: float = 78.0
    btm_energy_usd_per_mwh: float = 115.0
    bridge_capex_usd_per_mw: float = 1_400_000.0
    pre_delivery_standby_mw: float = 0.0
    pre_delivery_obligation_usd: float = 0.0
    as_of: str = "2026-06-01"
    source: str = "BTM modular microgrid/BESS bridging planning assumption"
    evidence_class: str = "ASSUMPTION"

    def __post_init__(self) -> None:
        _strict_bool("btm.enabled", self.enabled)


@dataclass(frozen=True)
class _CapacityProxy:
    """Illustrative coefficients shared by the calculation and its input snapshot."""

    base_fraction: float = 0.90
    oversubscription_penalty: float = 0.12
    reference_gbps: float = 400.0
    shortfall_divisor_gbps: float = 2000.0
    lower_fraction: float = 0.25
    upper_fraction: float = 0.95

    def fraction(self, oversubscription: float, bandwidth_gbps: float) -> float:
        scaled = self.base_fraction / (1.0 + self.oversubscription_penalty * (oversubscription - 1.0))
        penalty = max(0.0, self.reference_gbps - bandwidth_gbps) / self.shortfall_divisor_gbps
        return max(self.lower_fraction, min(self.upper_fraction, scaled - penalty))


def validate_fabric_envelope(env: FabricEnvelope, reference_date: Optional[datetime.date] = None) -> None:
    """Fail-closed coherent-cluster fabric gate: refuses multi-site pooling & undated specs."""
    if not isinstance(env, FabricEnvelope):
        raise ValueError(f"env must be a FabricEnvelope, got {env!r}")
    ref = _resolve_reference_date(reference_date)
    _check_non_empty_str("fabric_id", env.fabric_id)
    single_site = _strict_bool("single_coherent_site", env.single_coherent_site)
    if single_site is not True:
        raise ValueError("Refused: multi-site inventory cannot be combined into one coherent fabric")

    if not isinstance(env.failure_domains, tuple) or len(env.failure_domains) == 0:
        raise ValueError("Refused: failure_domains must be a non-empty tuple of non-empty strings")
    for idx, domain in enumerate(env.failure_domains):
        if type(domain) is not str or not domain.strip():
            raise ValueError(
                f"Refused: failure_domains[{idx}] must be a non-empty non-whitespace string, got {domain!r}"
            )

    accelerators = _positive_int("accelerators", env.accelerators)
    max_acc = _validate_dated_metric(
        "max_accelerators_per_fabric", env.max_accelerators_per_fabric, ref=ref, require_int=True
    )
    scale_up_dom = _validate_dated_metric(
        "scale_up_domain_size", env.scale_up_domain_size, ref=ref, require_int=True
    )
    _validate_dated_metric("scale_up_bw_gbps_unidir", env.scale_up_bw_gbps_unidir, ref=ref)
    _validate_dated_metric("scale_out_bw_gbps", env.scale_out_bw_gbps, ref=ref)
    oversub = _validate_dated_metric("scale_out_oversubscription", env.scale_out_oversubscription, ref=ref)
    _validate_dated_metric("checkpoint_bw_gbps", env.checkpoint_bw_gbps, ref=ref)
    _validate_dated_metric("it_kw_per_accelerator", env.it_kw_per_accelerator, ref=ref)
    pue = _validate_dated_metric("pue", env.pue, ref=ref)
    overhead = _validate_dated_metric(
        "network_storage_overhead_fraction", env.network_storage_overhead_fraction, ref=ref, allow_zero=True
    )

    if overhead > 1.0:
        raise ValueError("network_storage_overhead_fraction must be in [0, 1], e.g. 0.14 for 14%")
    if pue < 1.0:
        raise ValueError("pue must be >= 1.0")
    if oversub < 1.0:
        raise ValueError("scale_out_oversubscription must be >= 1.0")
    if scale_up_dom > max_acc:
        raise ValueError(
            f"Refused: scale_up_domain_size ({scale_up_dom}) exceeds "
            f"max_accelerators_per_fabric ({max_acc})"
        )
    if accelerators > max_acc:
        raise ValueError(
            f"Refused: {accelerators} accelerators exceeds single-fabric ceiling {max_acc}"
        )
    _compute_envelope_power_mw(env)


def _compute_envelope_power_mw(env: FabricEnvelope) -> Tuple[float, float]:
    """Derive IT and facility power (MW) fail-closed against overflow or serialized zero."""
    acc = float(env.accelerators)
    it_kw = float(env.it_kw_per_accelerator.value)
    overhead = float(env.network_storage_overhead_fraction.value)
    pue = float(env.pue.value)

    overhead_factor = _require_finite("network_storage_overhead_factor", 1.0 + overhead)
    it_kw_total = _require_finite_nonneg("it_load_kw", acc * it_kw * overhead_factor)
    it_mw = _require_positive_serialized("it_load_mw", it_kw_total / 1000.0, ndigits=3)
    facility_mw = _require_positive_serialized("facility_power_mw", it_mw * pue, ndigits=3)
    return it_mw, facility_mw


def validate_workload_requirements(
    req: WorkloadFabricRequirements, reference_date: Optional[datetime.date] = None
) -> None:
    """Validate dated workload fabric minima fail-closed."""
    if not isinstance(req, WorkloadFabricRequirements):
        raise ValueError(f"workload_requirements must be a WorkloadFabricRequirements, got {req!r}")
    ref = _resolve_reference_date(reference_date)
    _check_non_empty_str("workload_requirements.workload_id", req.workload_id)
    _validate_dated_metric(
        "workload_requirements.min_scale_up_domain_size",
        req.min_scale_up_domain_size,
        ref=ref,
        require_int=True,
    )
    _validate_dated_metric(
        "workload_requirements.min_scale_up_bw_gbps_unidir",
        req.min_scale_up_bw_gbps_unidir,
        ref=ref,
    )
    _validate_dated_metric(
        "workload_requirements.min_scale_out_bw_gbps",
        req.min_scale_out_bw_gbps,
        ref=ref,
    )
    max_oversub = _validate_dated_metric(
        "workload_requirements.max_scale_out_oversubscription",
        req.max_scale_out_oversubscription,
        ref=ref,
    )
    if max_oversub < 1.0:
        raise ValueError("workload_requirements.max_scale_out_oversubscription must be >= 1.0")
    _validate_dated_metric(
        "workload_requirements.min_checkpoint_bw_gbps",
        req.min_checkpoint_bw_gbps,
        ref=ref,
    )


def qualify_fabric_for_workload(
    env: FabricEnvelope,
    requirements: Optional[WorkloadFabricRequirements] = None,
    reference_date: Optional[datetime.date] = None,
) -> FabricQualificationResult:
    """Evaluate whether a validated single-site fabric satisfies explicit workload minima."""
    ref = _resolve_reference_date(reference_date)
    validate_fabric_envelope(env, reference_date=ref)
    req = requirements if requirements is not None else default_workload_requirements()
    validate_workload_requirements(req, reference_date=ref)

    failures = []
    if env.accelerators < req.min_scale_up_domain_size.value:
        failures.append(
            f"accelerators ({env.accelerators}) < required minimum scale-up domain "
            f"({req.min_scale_up_domain_size.value})"
        )
    if env.scale_up_domain_size.value < req.min_scale_up_domain_size.value:
        failures.append(
            f"scale_up_domain_size ({env.scale_up_domain_size.value}) < required minimum "
            f"({req.min_scale_up_domain_size.value})"
        )
    if float(env.scale_up_bw_gbps_unidir.value) < float(req.min_scale_up_bw_gbps_unidir.value):
        failures.append(
            f"scale_up_bw_gbps_unidir ({float(env.scale_up_bw_gbps_unidir.value)} Gbit/s) < required minimum "
            f"({float(req.min_scale_up_bw_gbps_unidir.value)} Gbit/s)"
        )
    if float(env.scale_out_bw_gbps.value) < float(req.min_scale_out_bw_gbps.value):
        failures.append(
            f"scale_out_bw_gbps ({float(env.scale_out_bw_gbps.value)} Gbit/s) < required minimum "
            f"({float(req.min_scale_out_bw_gbps.value)} Gbit/s)"
        )
    if float(env.scale_out_oversubscription.value) > float(req.max_scale_out_oversubscription.value):
        failures.append(
            f"scale_out_oversubscription ({float(env.scale_out_oversubscription.value)}:1) > allowed maximum "
            f"({float(req.max_scale_out_oversubscription.value)}:1)"
        )
    if float(env.checkpoint_bw_gbps.value) < float(req.min_checkpoint_bw_gbps.value):
        failures.append(
            f"checkpoint_bw_gbps ({float(env.checkpoint_bw_gbps.value)} Gbit/s) < required minimum "
            f"({float(req.min_checkpoint_bw_gbps.value)} Gbit/s)"
        )

    return FabricQualificationResult(
        qualified=len(failures) == 0,
        workload_id=req.workload_id,
        failures=tuple(failures),
        evidence_class="SIMULATED",
    )


def _canonical_input_digest(payload: Dict[str, Any]) -> str:
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _savings_usd(value: float) -> float:
    """Preserve the sign of sub-cent savings because zero is the decision boundary."""
    return round(value, 2) or value


def _savings_text(value: float) -> str:
    if value and not round(value, 2):
        return f"{value:.6g} USD"
    return f"{value:,.2f} USD"


@dataclass(frozen=True)
class EnergizedShellAssessment:
    """Decision record quantifying energized-MW timing, stranded silicon cost, and BTM bridging."""

    fabric_id: str
    accelerators: int
    it_load_mw: float
    facility_power_mw: float
    coherent_fabric_qualified: bool
    fabric_qualification_workload_id: str
    fabric_qualification_failures: Tuple[str, ...]
    conditional_goodput_proxy: Optional[float]
    conditional_useful_accelerators_per_mw: Optional[float]
    capacity_metric_units: str
    grid_ready_weeks: float
    grid_binding_constraint: str
    stranded_weeks_grid_only: float
    stranded_silicon_cost_usd_grid_only: float
    btm_ready_weeks: Optional[float]
    btm_bridge_overlap_weeks: Optional[float]
    btm_pre_delivery_cost_usd: Optional[float]
    stranded_weeks_with_btm: Optional[float]
    btm_bridge_cost_usd: Optional[float]
    net_savings_with_btm_usd: Optional[float]
    electrical_readiness_verdict: str  # PASS_GRID | CONDITIONAL_BTM_BRIDGE | REFUSE_STRANDED
    gate_decision: str  # PASS_GRID | CONDITIONAL_BTM_BRIDGE | REFUSE_STRANDED | REFUSE_UNQUALIFIED_FABRIC
    gate_reason: str
    reference_date: str
    assumptions_snapshot: Dict[str, Any]
    schedule: Dict[str, Any]
    pricing: Dict[str, Any]
    input_digest: str
    evidence_class: str = "SIMULATED"

    def __post_init__(self) -> None:
        _positive_int("accelerators", self.accelerators)
        _require_positive_serialized("it_load_mw", self.it_load_mw, ndigits=3)
        _require_positive_serialized("facility_power_mw", self.facility_power_mw, ndigits=3)
        if self.conditional_goodput_proxy is not None:
            _require_positive_serialized(
                "conditional_goodput_proxy", self.conditional_goodput_proxy, ndigits=4
            )
        if self.conditional_useful_accelerators_per_mw is not None:
            _require_positive_serialized(
                "conditional_useful_accelerators_per_mw",
                self.conditional_useful_accelerators_per_mw,
                ndigits=2,
            )
        _require_finite_nonneg("grid_ready_weeks", self.grid_ready_weeks)
        _require_finite_nonneg("stranded_weeks_grid_only", self.stranded_weeks_grid_only)
        _require_finite_nonneg(
            "stranded_silicon_cost_usd_grid_only", self.stranded_silicon_cost_usd_grid_only
        )
        if self.btm_ready_weeks is not None:
            _require_finite_nonneg("btm_ready_weeks", self.btm_ready_weeks)
        if self.btm_bridge_overlap_weeks is not None:
            _require_finite_nonneg("btm_bridge_overlap_weeks", self.btm_bridge_overlap_weeks)
        if self.btm_pre_delivery_cost_usd is not None:
            _require_finite_nonneg("btm_pre_delivery_cost_usd", self.btm_pre_delivery_cost_usd)
        if self.stranded_weeks_with_btm is not None:
            _require_finite_nonneg("stranded_weeks_with_btm", self.stranded_weeks_with_btm)
        if self.btm_bridge_cost_usd is not None:
            _require_finite_nonneg("btm_bridge_cost_usd", self.btm_bridge_cost_usd)
        if self.net_savings_with_btm_usd is not None:
            _require_finite("net_savings_with_btm_usd", self.net_savings_with_btm_usd)
        json.dumps(self.to_dict(), allow_nan=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": "energized-shell-readiness/v1",
            "evidence_class": self.evidence_class,
            "reference_date": self.reference_date,
            "input_digest": self.input_digest,
            "fabric_id": self.fabric_id,
            "accelerators": self.accelerators,
            "it_load_mw": round(self.it_load_mw, 3),
            "facility_power_mw": round(self.facility_power_mw, 3),
            "coherent_fabric_qualified": self.coherent_fabric_qualified,
            "fabric_qualification_workload_id": self.fabric_qualification_workload_id,
            "fabric_qualification_failures": list(self.fabric_qualification_failures),
            "conditional_goodput_proxy": (
                round(self.conditional_goodput_proxy, 4)
                if self.conditional_goodput_proxy is not None
                else None
            ),
            "conditional_useful_accelerators_per_mw": (
                round(self.conditional_useful_accelerators_per_mw, 2)
                if self.conditional_useful_accelerators_per_mw is not None
                else None
            ),
            "capacity_metric_units": self.capacity_metric_units,
            "grid_ready_weeks": self.grid_ready_weeks,
            "grid_binding_constraint": self.grid_binding_constraint,
            "stranded_weeks_grid_only": self.stranded_weeks_grid_only,
            "stranded_silicon_cost_usd_grid_only": round(self.stranded_silicon_cost_usd_grid_only, 2),
            "btm_ready_weeks": self.btm_ready_weeks,
            "btm_bridge_overlap_weeks": self.btm_bridge_overlap_weeks,
            "btm_pre_delivery_cost_usd": (
                round(self.btm_pre_delivery_cost_usd, 2)
                if self.btm_pre_delivery_cost_usd is not None
                else None
            ),
            "stranded_weeks_with_btm": self.stranded_weeks_with_btm,
            "btm_bridge_cost_usd": (
                round(self.btm_bridge_cost_usd, 2) if self.btm_bridge_cost_usd is not None else None
            ),
            "net_savings_with_btm_usd": (
                _savings_usd(self.net_savings_with_btm_usd)
                if self.net_savings_with_btm_usd is not None
                else None
            ),
            "electrical_readiness_verdict": self.electrical_readiness_verdict,
            "gate_decision": self.gate_decision,
            "gate_reason": self.gate_reason,
            "schedule": deepcopy(self.schedule),
            "pricing": deepcopy(self.pricing),
            "assumptions_snapshot": deepcopy(self.assumptions_snapshot),
        }

    def to_json(self, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)


def _elapsed_weeks(later: float, earlier: float) -> float:
    """Subtract the reported decimal dates before converting the duration to float."""
    if later <= earlier:
        return 0.0
    # Isolate the subtraction from caller precision. Finite binary64 strings can
    # span 309 integer and 324 fractional places, even for widely spaced dates.
    context = Context(prec=309 + 324)
    return float(context.subtract(Decimal(str(later)), Decimal(str(earlier))))


def _wait_text(weeks: float, limit: float) -> str:
    """Suppress subtraction noise, unless that would obscure a threshold crossing."""
    text = f"{weeks:.12g}"
    shown = float(text)
    if not math.isfinite(shown) or (shown > limit) != (weeks > limit) or (shown < limit) != (weeks < limit):
        return str(weeks)
    return text


def evaluate_energized_shell(
    env: FabricEnvelope,
    schedule: GridMepSchedule,
    btm: Optional[BtmBridgeSpec] = None,
    reference_date: Optional[datetime.date] = None,
    workload_requirements: Optional[WorkloadFabricRequirements] = None,
) -> EnergizedShellAssessment:
    """Compute critical-path energized MW, stranded-silicon carry cost, and BTM bridging gate."""
    ref = _resolve_reference_date(reference_date)
    req = workload_requirements if workload_requirements is not None else default_workload_requirements()
    fabric_qual = qualify_fabric_for_workload(env, requirements=req, reference_date=ref)

    if not isinstance(schedule, GridMepSchedule):
        raise ValueError(f"schedule must be a GridMepSchedule, got {schedule!r}")
    si_wk = _finite_pos("silicon_delivery_weeks", schedule.silicon_delivery_weeks, allow_zero=True)
    util_wk = _finite_pos("utility_interconnection_weeks", schedule.utility_interconnection_weeks)
    lpt_wk = _finite_pos("lpt_transformer_weeks", schedule.lpt_transformer_weeks)
    swg_wk = _finite_pos("mv_lv_switchgear_weeks", schedule.mv_lv_switchgear_weeks)
    grid_mwh = _finite_pos("grid_energy_usd_per_mwh", schedule.grid_energy_usd_per_mwh)
    carry_rate = _finite_pos("annual_financing_carry_rate", schedule.annual_financing_carry_rate)
    capex_acc = _finite_pos("capex_usd_per_accelerator", schedule.capex_usd_per_accelerator)
    max_strand = _finite_pos("max_tolerable_stranded_weeks", schedule.max_tolerable_stranded_weeks, allow_zero=True)
    grid_provenance = _provenance("schedule", schedule.source, schedule.as_of, schedule.evidence_class, ref)
    financing_provenance = _provenance(
        "financing", schedule.financing_source, schedule.financing_as_of, schedule.financing_evidence_class, ref
    )
    capex_provenance = _provenance(
        "capex", schedule.capex_source, schedule.capex_as_of, schedule.capex_evidence_class, ref
    )

    btm_enabled = False
    dep_wk: Optional[float] = None
    btm_mwh: Optional[float] = None
    btm_capex_mw: Optional[float] = None
    pre_standby_mw: Optional[float] = None
    pre_obligation_usd: Optional[float] = None
    btm_meta: Optional[Dict[str, Any]] = None

    if btm is not None:
        if not isinstance(btm, BtmBridgeSpec):
            raise ValueError(f"btm must be a BtmBridgeSpec or None, got {btm!r}")
        btm_enabled = _strict_bool("btm.enabled", btm.enabled)
        btm_meta = {"enabled": btm_enabled}

    if btm is not None and btm_enabled:
        dep_wk = _finite_pos("btm.deployment_weeks", btm.deployment_weeks)
        btm_mwh = _finite_pos("btm.btm_energy_usd_per_mwh", btm.btm_energy_usd_per_mwh)
        btm_capex_mw = _finite_pos("btm.bridge_capex_usd_per_mw", btm.bridge_capex_usd_per_mw, allow_zero=True)
        pre_standby_mw = _finite_pos("btm.pre_delivery_standby_mw", btm.pre_delivery_standby_mw, allow_zero=True)
        pre_obligation_usd = _finite_pos(
            "btm.pre_delivery_obligation_usd", btm.pre_delivery_obligation_usd, allow_zero=True
        )
        btm_meta = {
            "enabled": btm_enabled,
            "deployment_weeks": dep_wk,
            "pre_delivery_standby_mw": pre_standby_mw,
            "btm_energy_usd_per_mwh": btm_mwh,
            "bridge_capex_usd_per_mw": btm_capex_mw,
            "pre_delivery_obligation_usd": pre_obligation_usd,
            **_provenance("btm", btm.source, btm.as_of, btm.evidence_class, ref),
        }

    # Power conversion: IT load includes accelerators + network/storage overhead; facility MW multiplies by PUE
    it_mw, facility_mw = _compute_envelope_power_mw(env)

    # Conditional instantaneous accelerator-equivalent proxy: withheld unless single fabric qualifies
    conditional_goodput: Optional[float] = None
    conditional_useful_per_mw: Optional[float] = None
    proxy = _CapacityProxy()
    if fabric_qual.qualified:
        conditional_goodput = _require_positive_serialized(
            "conditional_goodput_proxy",
            proxy.fraction(float(env.scale_out_oversubscription.value), float(env.scale_out_bw_gbps.value)),
            ndigits=4,
        )
        conditional_useful_per_mw = _require_positive_serialized(
            "conditional_useful_accelerators_per_mw",
            (float(env.accelerators) * conditional_goodput) / facility_mw,
            ndigits=2,
        )

    # Grid-only critical path across utility queue, LPT transformers, and switchgear
    grid_components = {
        "utility_interconnection": util_wk,
        "lpt_transformer": lpt_wk,
        "mv_lv_switchgear": swg_wk,
    }
    grid_binding = max(grid_components, key=lambda k: grid_components[k])
    grid_ready = _require_finite_nonneg("grid_ready_weeks", grid_components[grid_binding])
    stranded_grid = _require_finite_nonneg("stranded_weeks_grid_only", _elapsed_weeks(grid_ready, si_wk))

    total_silicon_capex = _require_finite_nonneg(
        "total_silicon_capex_usd", float(env.accelerators) * capex_acc
    )
    weekly_carry_usd = _require_finite_nonneg("weekly_carry_usd", total_silicon_capex * (carry_rate / 52.0))
    stranded_cost_grid = _require_finite_nonneg(
        "stranded_silicon_cost_usd_grid_only", stranded_grid * weekly_carry_usd
    )

    btm_ready: Optional[float] = None
    bridge_overlap_weeks: Optional[float] = None
    btm_pre_delivery_cost: Optional[float] = None
    stranded_btm: Optional[float] = None
    btm_cost: Optional[float] = None
    net_savings: Optional[float] = None

    if btm_enabled:
        assert dep_wk is not None
        assert btm_mwh is not None
        assert btm_capex_mw is not None
        assert pre_standby_mw is not None
        assert pre_obligation_usd is not None

        # BTM still requires MV/LV switchgear inside the building envelope
        btm_ready = _require_finite_nonneg("btm_ready_weeks", max(dep_wk, swg_wk))
        # Effective energized date with BTM cannot be worse than waiting for the grid itself
        effective_ready_with_btm = _require_finite_nonneg(
            "effective_ready_with_btm", min(grid_ready, btm_ready)
        )
        stranded_btm = _require_finite_nonneg(
            "stranded_weeks_with_btm", _elapsed_weeks(effective_ready_with_btm, si_wk)
        )

        # Charge the facility power premium only while silicon and BTM are ready before the grid.
        bridge_overlap_weeks = _require_finite_nonneg(
            "btm_bridge_overlap_weeks", _elapsed_weeks(grid_ready, max(si_wk, btm_ready))
        )
        bridge_overlap_hours = _require_finite_nonneg(
            "btm_bridge_overlap_hours", bridge_overlap_weeks * 168.0
        )
        energy_premium_per_mwh = _require_finite_nonneg(
            "btm_energy_premium_usd_per_mwh", max(0.0, btm_mwh - grid_mwh)
        )
        energy_premium_per_hour = _require_finite_nonneg(
            "btm_energy_premium_usd_per_hour", energy_premium_per_mwh * facility_mw
        )
        energy_premium = _require_finite_nonneg(
            "btm_energy_premium_usd", energy_premium_per_hour * bridge_overlap_hours
        )

        # Optional pre-delivery standby draw or fixed take-or-pay obligation charged separately before silicon arrives
        pre_delivery_weeks = _require_finite_nonneg(
            "btm_pre_delivery_weeks", _elapsed_weeks(min(si_wk, grid_ready), btm_ready)
        )
        pre_delivery_hours = _require_finite_nonneg(
            "btm_pre_delivery_hours", pre_delivery_weeks * 168.0
        )
        pre_delivery_standby_rate = _require_finite_nonneg(
            "btm_pre_delivery_standby_usd_per_hour", btm_mwh * pre_standby_mw
        )
        pre_delivery_energy_cost = _require_finite_nonneg(
            "btm_pre_delivery_energy_cost_usd", pre_delivery_standby_rate * pre_delivery_hours
        )
        btm_pre_delivery_cost = _require_finite_nonneg(
            "btm_pre_delivery_cost_usd", pre_delivery_energy_cost + pre_obligation_usd
        )

        btm_capex_cost = _require_finite_nonneg("btm_capex_cost_usd", facility_mw * btm_capex_mw)
        btm_cost = _require_finite_nonneg(
            "btm_bridge_cost_usd", btm_capex_cost + energy_premium + btm_pre_delivery_cost
        )
        # Exactly the weeks of compute overlap are saved. Subtracting two
        # already converted waits can lose a short but positive interval.
        avoided_stranded_cost = _require_finite_nonneg(
            "avoided_stranded_cost_usd", bridge_overlap_weeks * weekly_carry_usd
        )
        net_savings = _require_finite("net_savings_with_btm_usd", avoided_stranded_cost - btm_cost)

    # Standalone electrical-readiness verdict (kept distinct from coherent fabric qualification)
    grid_wait = _wait_text(stranded_grid, max_strand)
    if stranded_grid <= max_strand:
        electrical_verdict = "PASS_GRID"
        electrical_reason = (
            f"Grid wait {grid_wait} wk is within the limit of {max_strand} wk "
            f"with a carrying cost of {stranded_cost_grid:,.2f} USD."
        )
        if net_savings is not None and net_savings > 0.0:
            electrical_reason += f" The optional bridge would save {_savings_text(net_savings)}."
    else:
        electrical_reason = f"Grid wait {grid_wait} wk ({grid_binding}) exceeds the limit of {max_strand} wk. "
        # Drive both the gate and its explanation from the same list of failed conditions.
        blockers = []
        if not btm_enabled:
            blockers.append("No enabled bridge.")
        else:
            assert bridge_overlap_weeks is not None and stranded_btm is not None and net_savings is not None
            bridge_wait = _wait_text(stranded_btm, max_strand)
            if bridge_overlap_weeks <= 0.0:
                blockers.append("No compute overlap before grid readiness.")
            if stranded_btm > max_strand:
                blockers.append(f"Remaining wait with bridge {bridge_wait} wk exceeds the limit of {max_strand} wk.")
            if net_savings <= 0.0:
                blockers.append(f"No positive net savings ({_savings_text(net_savings)}).")
        if blockers:
            electrical_verdict = "REFUSE_STRANDED"
            electrical_reason += " ".join(blockers)
        else:
            electrical_verdict = "CONDITIONAL_BTM_BRIDGE"
            electrical_reason += (
                f"BTM covers {bridge_overlap_weeks} wk, reducing the wait to {bridge_wait} wk "
                f"and saving {_savings_text(net_savings)}."
            )

    if not fabric_qual.qualified:
        gate_decision = "REFUSE_UNQUALIFIED_FABRIC"
        joined_failures = "; ".join(fabric_qual.failures)
        gate_reason = (
            f"Refused: single-site fabric does not meet workload '{fabric_qual.workload_id}' minima "
            f"({joined_failures}). Electrical readiness alone: {electrical_verdict}. {electrical_reason}"
        )
    else:
        gate_decision = electrical_verdict
        gate_reason = electrical_reason

    assumptions_snapshot: Dict[str, Any] = {
        "capacity_proxy": {
            "source": "Scenario assumptions for the instantaneous capacity proxy",
            "as_of": ref.isoformat(),
            "evidence_class": "ASSUMPTION",
            **asdict(proxy),
        },
        "fabric_envelope": {
            "fabric_id": env.fabric_id,
            "single_coherent_site": env.single_coherent_site,
            "accelerators": env.accelerators,
            "failure_domains": list(env.failure_domains),
            "max_accelerators_per_fabric": env.max_accelerators_per_fabric.to_dict(),
            "scale_up_domain_size": env.scale_up_domain_size.to_dict(),
            "scale_up_bw_gbps_unidir": env.scale_up_bw_gbps_unidir.to_dict(),
            "scale_out_bw_gbps": env.scale_out_bw_gbps.to_dict(),
            "scale_out_oversubscription": env.scale_out_oversubscription.to_dict(),
            "checkpoint_bw_gbps": env.checkpoint_bw_gbps.to_dict(),
            "it_kw_per_accelerator": env.it_kw_per_accelerator.to_dict(),
            "pue": env.pue.to_dict(),
            "network_storage_overhead_fraction": env.network_storage_overhead_fraction.to_dict(),
        },
        "workload_requirements": {
            "workload_id": req.workload_id,
            "min_scale_up_domain_size": req.min_scale_up_domain_size.to_dict(),
            "min_scale_up_bw_gbps_unidir": req.min_scale_up_bw_gbps_unidir.to_dict(),
            "min_scale_out_bw_gbps": req.min_scale_out_bw_gbps.to_dict(),
            "max_scale_out_oversubscription": req.max_scale_out_oversubscription.to_dict(),
            "min_checkpoint_bw_gbps": req.min_checkpoint_bw_gbps.to_dict(),
        },
    }
    schedule_snapshot: Dict[str, Any] = {
        "silicon_delivery_weeks": si_wk,
        "utility_interconnection_weeks": util_wk,
        "lpt_transformer_weeks": lpt_wk,
        "mv_lv_switchgear_weeks": swg_wk,
        "max_tolerable_stranded_weeks": max_strand,
        **grid_provenance,
        "btm": btm_meta,
    }
    pricing_snapshot: Dict[str, Any] = {
        "grid_energy_usd_per_mwh": grid_mwh,
        "annual_financing_carry_rate": carry_rate,
        "capex_usd_per_accelerator": capex_acc,
        "provenance": {
            "grid_energy_usd_per_mwh": grid_provenance,
            "annual_financing_carry_rate": financing_provenance,
            "capex_usd_per_accelerator": capex_provenance,
        },
    }

    input_digest = _canonical_input_digest(
        {
            "reference_date": ref.isoformat(),
            "assumptions_snapshot": assumptions_snapshot,
            "schedule": schedule_snapshot,
            "pricing": pricing_snapshot,
        }
    )

    return EnergizedShellAssessment(
        fabric_id=env.fabric_id,
        accelerators=env.accelerators,
        it_load_mw=it_mw,
        facility_power_mw=facility_mw,
        coherent_fabric_qualified=fabric_qual.qualified,
        fabric_qualification_workload_id=fabric_qual.workload_id,
        fabric_qualification_failures=fabric_qual.failures,
        conditional_goodput_proxy=conditional_goodput,
        conditional_useful_accelerators_per_mw=conditional_useful_per_mw,
        capacity_metric_units=CAPACITY_METRIC_UNITS,
        grid_ready_weeks=grid_ready,
        grid_binding_constraint=grid_binding,
        stranded_weeks_grid_only=stranded_grid,
        stranded_silicon_cost_usd_grid_only=stranded_cost_grid,
        btm_ready_weeks=btm_ready,
        btm_bridge_overlap_weeks=bridge_overlap_weeks,
        btm_pre_delivery_cost_usd=btm_pre_delivery_cost,
        stranded_weeks_with_btm=stranded_btm,
        btm_bridge_cost_usd=btm_cost,
        net_savings_with_btm_usd=net_savings,
        electrical_readiness_verdict=electrical_verdict,
        gate_decision=gate_decision,
        gate_reason=gate_reason,
        reference_date=ref.isoformat(),
        assumptions_snapshot=assumptions_snapshot,
        schedule=schedule_snapshot,
        pricing=pricing_snapshot,
        input_digest=input_digest,
    )
