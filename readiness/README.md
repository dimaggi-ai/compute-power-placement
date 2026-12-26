# Energized-Shell Readiness & BTM Microgrid Bridging (`readiness/`)

**What it is:** A coherent-cluster-gated electrical delivery model quantifying utility interconnection queues, Large Power Transformer (LPT) and MV/LV switchgear lead times, stranded-silicon financing carry cost, behind-the-meter (BTM) microgrid bridging break-even, and conditional instantaneous accelerator-equivalents per energized facility MW.

**Who uses it:** AI infrastructure capacity planners, energy managers, and compute finance teams qualifying energized-shell commitments before signing hardware tranches.

## Run in 60 seconds (clean clone, stdlib Python 3.11+)

```bash
python3 -m readiness.cli demo
python3 -m unittest discover -s readiness -p 'test_*.py' -v
```

## Evidence Labels, Units & Limits
- **Allowed input evidence classes:** `EXTERNAL`, `ASSUMPTION`, `SIMULATED`, `EMULATED-MEASURED`, each bound to a canonical `YYYY-MM-DD` date (`as_of <= reference_date`) and non-empty source string.
- **`ASSUMPTION`:** Utility queue (156–338 wk), LPT (120–168 wk), switchgear (40–84 wk), and BTM microgrid (52–104 wk) ranges are dated public-study assumptions.
- **`SIMULATED`:** All stranded-silicon costs, BTM break-even numbers, electrical readiness verdicts (`PASS_GRID` / `CONDITIONAL_BTM_BRIDGE` / `REFUSE_STRANDED`), fabric qualification verdicts (`coherent_fabric_qualified`), and combined gate verdicts (`PASS_GRID` / `CONDITIONAL_BTM_BRIDGE` / `REFUSE_STRANDED` / `REFUSE_UNQUALIFIED_FABRIC`) are deterministic offline models.
- **Electrical readiness vs. coherent fabric qualification:** `electrical_readiness_verdict` is reported independently from `coherent_fabric_qualified`. If a single-site fabric fails explicit workload minima (`scale_up_domain_size`, `scale_up_bw_gbps_unidir`, `scale_out_bw_gbps`, `scale_out_oversubscription`, `checkpoint_bw_gbps`), the combined gate refuses commitment (`REFUSE_UNQUALIFIED_FABRIC`) and withholds `conditional_useful_accelerators_per_mw` (`None`).
- **Units:** `conditional_useful_accelerators_per_mw` is an instantaneous conditional proxy (accelerator-equivalents per facility MW), explicitly separated from time-integrated accelerator-hours.
- **Full-load BTM overlap:** Incremental full-load BTM energy is charged only over `max(0, grid_ready_weeks - max(silicon_delivery_weeks, btm_ready_weeks))`; pre-delivery standby draw (`pre_delivery_standby_mw`) and take-or-pay obligations (`pre_delivery_obligation_usd`) are explicit separate parameters defaulting to `0.0`.
- **Reconstructible provenance:** Every verdict carries `reference_date`, `schedule`, `pricing`, a complete dated `assumptions_snapshot`, and a canonical SHA-256 `input_digest`, serialized with strict JSON (`allow_nan=False`).
- **Fail-closed finite numerics:** Oversized integers, intermediate arithmetic overflow, non-finite prices/carry/savings or proxy outputs, and derived IT/facility power that is zero, non-finite, or rounds to `0.0` MW in serialized output are refused with `ValueError` before any verdict is returned.
