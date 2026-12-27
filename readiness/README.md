# Energized-Shell Readiness & BTM Microgrid Bridging (`readiness/`)

**What it is:** A coherent-cluster-gated electrical delivery model quantifying utility interconnection queues, Large Power Transformer (LPT) and MV/LV switchgear lead times, stranded-silicon financing carry cost, behind-the-meter (BTM) microgrid bridging break-even, and conditional instantaneous accelerator-equivalents per energized facility MW.

**Who uses it:** AI infrastructure capacity planners, energy managers, and compute finance teams qualifying energized-shell commitments before signing hardware tranches.

## Run in 60 seconds (clean clone, stdlib Python 3.11+)

```bash
python3 -m readiness.cli demo
python3 -m unittest discover -s readiness -p 'test_*.py' -v
```

## How to read a decision

All results are **`SIMULATED`**. This offline model checks a delivery plan. It cannot verify
commissioning, measure application throughput or authorize a purchase.

1. Grid readiness is the latest of utility interconnection, large power transformer (LPT)
   delivery and switchgear delivery. The grid wait starts at silicon delivery and bottoms out
   at zero. The weekly cost of waiting is
   `accelerators × capex per accelerator × annual financing carry rate / 52` in USD.
2. **`PASS_GRID`** takes precedence when the wait is within the limit (default **26 weeks**,
   inclusive). A cheaper behind-the-meter (BTM) option still appears as a potential saving.
3. Beyond that limit, **`CONDITIONAL_BTM_BRIDGE`** requires an enabled bridge, positive
   compute overlap before grid readiness, a remaining wait within the limit and strictly
   positive net savings. **`REFUSE_STRANDED`** lists the failed conditions. For example,
   silicon at week 50 and a bridge ready at week 78 still leave a 28-week wait even when
   the bridge saves money.
4. Check the separate `coherent_fabric_qualified` flag. Both the allocated accelerator count
   and the fabric's scale-up domain must meet the workload minimum (default 8). Scale-up,
   scale-out and checkpoint bandwidth must meet their minima and oversubscription must
   stay at or below its limit. A failure overrides the electrical verdict with
   **`REFUSE_UNQUALIFIED_FABRIC`** and withholds both capacity proxies. The original
   `electrical_readiness_verdict` remains visible. Multi-site pooling raises `ValueError`.

### What the bridge costs

Bridge readiness is the later of deployment and switchgear delivery. Subtract these costs
from the avoided weeks of carry to obtain net savings.

- Charge bridge capex per **facility MW**, including when there is no overlap.
- Charge the positive BTM energy premium over the grid rate per MWh for the full facility
  load during `max(0, grid_ready - max(silicon_delivery, bridge_ready))` weeks.
- Charge any standby MW at the BTM rate from bridge readiness until the earlier of grid
  readiness and silicon delivery, with a minimum duration of zero. Add any fixed pre-delivery
  obligation. Both standby draw and the obligation default to zero. Each week has 168 hours.

A later grid date can change a refusal to a conditional pass because more weeks of avoided
carry can cover the fixed bridge cost. Compare absolute delivery dates alongside the verdict.

### Capacity and evidence

`facility_MW = accelerators × IT_kW_per_accelerator × (1 + network_storage_overhead_fraction) × PUE / 1000`.
Enter the overhead as a fraction in [0, 1], for example 0.14 for 14%.

For a qualified fabric the model uses this instantaneous proxy, even when electrical delivery
is still pending. It does not count accelerator-hours.

```text
fraction = 0.90 / (1 + 0.12 × (oversubscription - 1)) - max(0, 400 - scale_out_Gbit_per_s) / 2000
conditional_useful_accelerators_per_mw = accelerators × clamp(fraction, 0.25, 0.95) / facility_MW
```

- `LEAD_TIME_BENCHMARKS` contains illustrative planning assumptions in weeks for utility
  interconnection (156–338), transformers (120–168), switchgear (40–84) and bridges (52–104).
  These ranges have no empirical calibration. The calculation uses the supplied schedule.
- Active inputs carry a source, a canonical `YYYY-MM-DD` date no later than `reference_date`
  and one of `EXTERNAL`, `ASSUMPTION`, `SIMULATED` or `EMULATED-MEASURED`. Labels are
  supplied by the caller. Proxy coefficients are scenario assumptions as of the reference date.
- **Report migration** — read grid and financing inputs from `pricing`. The three bridge
  prices (`btm_energy_usd_per_mwh`, `bridge_capex_usd_per_mw`, `pre_delivery_obligation_usd`)
  now live in `schedule.btm` with the bridge source, date and evidence class. An omitted
  bridge is null. A disabled one contributes only `{"enabled": false}`.
- Recompute `input_digest` as SHA-256 of UTF-8 Python `json.dumps` with sorted keys,
  `separators=(",", ":")` and `allow_nan=False` over `reference_date`, `schedule`, `pricing`
  and `assumptions_snapshot` (including `capacity_proxy`). Equal metric values like 1 and
  1.0 use the same representation. These snapshot changes affect previous digests.
- Decisions use unrounded values. JSON retains week precision and normally displays USD
  to cents. Nonzero net savings that round to zero retain their sign and precision.
  Invalid dates, non-finite numbers, arithmetic overflow and positive power or
  capacity figures that round to zero raise `ValueError`.
